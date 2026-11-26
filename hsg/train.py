"""Train the DINOv3 + DiT (rectified-flow) action policy on a local lerobot v3.0 dataset.

This is HSG-v2: the visual transformer is a TASK ENCODER fusing DINOv3 tokens with state
tokens (joint + gripper); the DiT's AdaLN condition is timestep-only by default. Heatmap
aux and the discrete gripper head read the encoder's final tokens (see docs/architecture.md).

Typical use:

    # 30 min subset, 10% held-out val
    python -m hsg.train \\
        --root dataset/my_dataset \\
        --minutes 30 --val-fraction 0.1 \\
        --steps 50000 --batch-size 16 \\
        --logger wandb --wandb-name base_dit_30min

    # Resume an earlier run
    python -m hsg.train --resume outputs/train/base_dit/step_0010000 --steps 50000

    # Fine-tune from a trained checkpoint (weights only: fresh optimizer, step 0, new
    # dataset), training only the action expert and the gripper head
    python -m hsg.train --root dataset/new_task \\
        --init-from outputs/train/base_dit/final \\
        --frozen-components vision_encoder,state_encoder,task_encoder,heatmap_head

    # Multi-GPU (DDP): one process per GPU; per-GPU batch = --batch-size
    # (global batch = N x batch). wandb/EMA/checkpoints/val run on rank 0 only;
    # per-horizon delta stats are computed once on rank 0 and broadcast.
    torchrun --standalone --nproc-per-node=N -m hsg.train ...
"""

from __future__ import annotations

import argparse
import builtins
import json
import os
import random
import re
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from hsg import HSGConfig, HSGPolicy, make_pre_post_processors
from hsg.components import (
    COMPONENTS,
    DEFAULT_FROZEN,
    VISION_ENCODER,
    assert_trainable,
    frozen_summary,
    parse_components,
)
from hsg.data import (
    LanguageWrapper,
    _load_episodes_meta,
    compute_delta_perhorizon_stats,
    dataset_tasks,
    episode_tasks,
    load_paraphrases,
    make_dataset,
    pick_episodes_for_duration,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Dataset
    p.add_argument("--root", type=Path, default=Path("dataset/my_dataset"))
    p.add_argument("--minutes", type=float, default=30.0, help="Cap dataset duration. 0 = full set.")
    p.add_argument("--episode-selection", choices=["prefix", "random"], default="prefix")
    p.add_argument("--seed", type=int, default=42)
    # Validation
    p.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="Held-out fraction of selected episodes used for validation. 0 disables validation.",
    )
    p.add_argument("--val-freq", type=int, default=2000, help="Run validation every N steps.")
    p.add_argument(
        "--val-max-batches",
        type=int,
        default=50,
        help="Cap on val batches per evaluation pass (set to 0 for full val).",
    )
    # Structure
    # Default chunk 50: on the robot, chunk 16 < 30 < 50 on a place task,
    # and the executed-window error (val rf_exec) agreed — the far rows that never execute
    # still make the executed ones better (joint trajectory sampling / mode commitment).
    p.add_argument("--chunk-size", type=int, default=50)
    p.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Rows consumed per prediction by select_action (default: = --chunk-size).",
    )
    # DINOv3 backbone
    p.add_argument(
        "--dinov3-model-id",
        default="facebook/dinov3-vits16-pretrain-lvd1689m",
        help="HF model id for the frozen DINOv3 backbone.",
    )
    p.add_argument("--dinov3-input-size", type=int, default=224)
    p.add_argument(
        "--unfreeze-dinov3",
        action="store_true",
        help="Legacy alias: remove vision_encoder from the frozen set (default: frozen).",
    )
    p.add_argument(
        "--frozen-components",
        default=None,
        help=(
            "Components whose weights are NOT trained, comma-separated, or 'none'. "
            f"Choices: {', '.join(COMPONENTS)}. Default: {','.join(DEFAULT_FROZEN)} "
            "(on --resume: the checkpoint's setting). Replaces the default set entirely."
        ),
    )
    p.add_argument(
        "--vision-proj-dim",
        type=int,
        default=512,
        help="Channel width of the 1×1 per-camera projection over DINOv3 patches.",
    )
    # DiT action expert (rectified flow)
    p.add_argument("--dit-num-layers", type=int, default=6)
    p.add_argument("--dit-dim", type=int, default=256)
    p.add_argument("--dit-num-heads", type=int, default=4)
    p.add_argument("--dit-mlp-ratio", type=float, default=4.0)
    # Cross-attention K/V source. v2 default: 'transformer' (the task encoder).
    p.add_argument(
        "--obs-kv-mode",
        choices=["shared", "per_block_linear", "transformer"],
        default="transformer",
        help="K/V source: 'transformer' (task encoder, v2 default), 'shared' (one Linear), "
        "or 'per_block_linear' (L Linears). Legacy modes require --no-state-to-encoder "
        "--dit-state-condition.",
    )
    p.add_argument("--visual-transformer-heads", type=int, default=None)
    p.add_argument("--visual-transformer-mlp-ratio", type=float, default=2.0)
    p.add_argument("--visual-transformer-dropout", type=float, default=0.0)
    # v2 Task Encoder — state tokens into the encoder; DiT AdaLN is timestep-only.
    p.add_argument(
        "--no-state-to-encoder",
        action="store_true",
        help="Ablation: do NOT inject state tokens into the task encoder (legacy "
        "state path; pair with --dit-state-condition).",
    )
    p.add_argument(
        "--state-token-dropout",
        type=float,
        default=0.1,
        help="Train-time per-token probability of replacing a state token with a learned "
        "null token (proprioception-shortcut guard). 0 disables.",
    )
    p.add_argument(
        "--dit-state-condition",
        action="store_true",
        help="Ablation: ALSO add MLP(state) to the DiT AdaLN condition (legacy behavior). "
        "Default: timestep-only.",
    )
    # Heatmap aux (Hindsight Spatial Guidance) — VT-only. Pass nothing to disable.
    p.add_argument(
        "--heatmap-cameras",
        nargs="*",
        default=None,
        help="Image keys to supervise with a target-object heatmap head (requires "
        "--obs-kv-mode transformer). Pass nothing to disable HSG (pure baseline).",
    )
    p.add_argument(
        "--heatmap-root",
        type=Path,
        default=None,
        help="Directory of precomputed heatmaps. Defaults to {root}/heatmaps when enabled.",
    )
    p.add_argument(
        "--heatmap-skip-zero-frames",
        action="store_true",
        help="Mask all-zero heatmap GT frames out of the aux loss (heatmap_valid=0). "
        "Zero frames mix true negatives with DETECTOR DROPOUTS (false-negative "
        "supervision); aux-only usage needs only the positive localization signal.",
    )
    p.add_argument(
        "--no-heatmap-aux-loss",
        action="store_true",
        help="Disable the heatmap aux loss even if --heatmap-cameras is set.",
    )
    p.add_argument("--heatmap-aux-loss-weight", type=float, default=1.0)
    p.add_argument(
        "--heatmap-aux-head-type",
        choices=["conv", "token_mlp"],
        default="conv",
        help="VT heatmap head: 'conv' (A, ConvTranspose + GroupNorm) or 'token_mlp' "
        "(B, norm-free per-patch MLP).",
    )
    p.add_argument("--norm-type", choices=["group"], default="group",
                   help="2D norm inside the conv aux head (GroupNorm = EMA-clean).")
    p.add_argument("--gn-num-groups", type=int, default=32)
    # Delta action — arm joints predicted as deltas vs current state (gripper/base absolute).
    p.add_argument(
        "--delta-action",
        action="store_true",
        help="Predict arm-joint actions as deltas relative to the current state.",
    )
    p.add_argument(
        "--delta-action-dims",
        type=int,
        nargs="*",
        default=None,
        help="Override delta action indices (default: auto = every 'arm_*' action dim).",
    )
    p.add_argument(
        "--qk-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Per-head RMSNorm on attention Q/K (task encoder + DiT self/cross attention). "
        "Bounds attention logits to prevent long-run entropy-collapse divergence "
        "(ViT-22B recipe; bf16 diverged without it, ran 200k "
        "clean with it). DEFAULT ON since bf16 is the default precision; --no-qk-norm "
        "reproduces the legacy architecture. NOTE: the HSGConfig dataclass default stays "
        "False on purpose — checkpoints saved before the field existed must keep loading "
        "as the qk-norm-free architecture. Architecture flag — resume-pinned.",
    )
    p.add_argument(
        "--loss-on-pad",
        action="store_true",
        help="Include the padded chunk tail (episode-final-frame repeats) in the rf and "
        "gripper losses — the policy learns to HOLD the final pose and keep emitting the "
        "flipped end-signal trigger past the episode end (pi-style). Default: masked.",
    )
    # Training-time RTC (arXiv:2512.05964) — simulate the inference delay during training:
    # per sample, d ~ Unif{0..max_delay} GT actions are fed clean as the chunk prefix with
    # per-token flow timestep t=1, and the RF loss covers the postfix only. Serving then
    # hard-clamps the prefix each Euler step with zero overhead, replacing
    # the soft-guided inference-time RTC. Weight-compatible with existing checkpoints (the
    # per-token AdaLN path reuses the same parameters) — enable it on a resume to fine-tune
    # prefix conditioning into a trained model (paper recipe).
    p.add_argument(
        "--trtc",
        action="store_true",
        help="Training-time RTC: condition on clean GT action prefixes of random length "
        "d ~ Unif{0..trtc-max-delay} (t=1 per-token), loss on the postfix only. "
        "Resume-pinned.",
    )
    # PCGrad (AFP, arXiv:2607.10655 Appendix A) — asymmetric gradient surgery for the
    # heatmap aux loss: when grad(heatmap) conflicts with grad(rf+gripper) (negative dot),
    # project the heatmap gradient away from the action direction; the action gradient is
    # never touched. Costs one extra backward per step. Single-process training only.
    p.add_argument(
        "--pcgrad",
        action="store_true",
        help="Project the heatmap aux gradient off the action gradient when they "
        "conflict (asymmetric PCGrad). Logs train/pcgrad_conflict and train/grad_cos.",
    )
    p.add_argument(
        "--eval-only",
        action="store_true",
        help="With --resume: build the exact training-time val split, evaluate the "
        "checkpoint's (EMA) weights once, print an [eval] line, and exit — no training, "
        "no logger. Re-scores old checkpoints with metrics added later (e.g. rf_exec).",
    )
    p.add_argument(
        "--trtc-max-delay",
        type=int,
        default=4,
        help="TRTC: largest simulated inference delay in controller steps (default 4; "
        "serving runs d=1-2 at ~30ms/step @30Hz, the tail covers latency jitter). "
        "Must satisfy max_delay <= chunk - rtc_stride at serving time.",
    )
    p.add_argument(
        "--trtc-delay-decay",
        type=float,
        default=0.5,
        help="TRTC delay distribution over {0..max}: P(d) proportional to decay^d "
        "(default 0.5 — the paper's sim recipe; keeps the executed rows' denoising "
        "supervision >=90%% and the d=0 no-prefix conditional at ~52%% of samples). "
        "0 = uniform (legacy; dilutes early-row supervision and biases toward prefix "
        "extrapolation).",
    )
    # Mixed precision — bf16 autocast (fp32 master weights/optimizer/EMA; no GradScaler
    # needed: bf16 shares fp32's exponent range). Runtime-only choice — not stored in the
    # checkpoint config, so a resume may freely switch precision.
    p.add_argument(
        "--precision",
        choices=["fp32", "bf16"],
        default="bf16",
        help="Forward/loss compute precision (default bf16 — 1.86x faster, matched "
        "convergence). bf16 wraps the forward pass in "
        "torch.autocast(cuda, bfloat16); params, grads, optimizer and EMA stay fp32.",
    )
    # Time-warped chunk sampling — phase-dependent speed (fast approach, precise end).
    p.add_argument(
        "--time-warp-gamma",
        type=float,
        default=0.0,
        help="Warp chunk sampling (progress ramp): γ raw frames per executed step at the "
        "episode start, smoothly down to 1 at the end (γx faster approach at the native "
        "control rate). 0/1 = off. Requires per-horizon delta norm; incompatible with "
        "--rtc and --time-warp-slope.",
    )
    p.add_argument(
        "--time-warp-slope",
        type=float,
        default=0.0,
        help="Warp chunk sampling (remaining ramp): speed = min(1 + slope·(frames left to "
        "episode end), --time-warp-max-speed). Keys the speed on the task phase instead of "
        "normalized progress, so heterogeneous demo start positions stop producing "
        "contradictory targets. 0 = off; mutually exclusive with --time-warp-gamma. "
        "e.g. 0.006 ≈ 2x start speed on a median 171-frame place episode.",
    )
    p.add_argument(
        "--time-warp-max-speed",
        type=float,
        default=3.0,
        help="Speed cap for --time-warp-slope (guards outlier-long episodes). <=1 = uncapped.",
    )
    p.add_argument(
        "--time-warp-hold",
        type=float,
        default=0.0,
        help="Unwarped precision tail for --time-warp-slope: the LAST N raw frames stay at "
        "exactly 1x (frames = executed steps there); the ramp counts remaining frames "
        "beyond this zone. 0 = off.",
    )
    p.add_argument(
        "--episodes-file",
        type=Path,
        default=None,
        help="JSON file holding a list of episode indices to train on (e.g. a curated, "
        "class-balanced subset). Applied after --minutes and --task-filter; the val "
        "split is drawn from this subset. Stored in the checkpoint config (provenance, "
        "resume-pinned).",
    )
    # v3 — language conditioning.
    p.add_argument(
        "--language-encoder",
        default="",
        help="HF id of a frozen sentence encoder (v3 baseline: "
        "ibm-granite/granite-embedding-30m-english). Non-empty => the policy takes each "
        "episode's task string as a command (one task-encoder token). Empty = no language "
        "(v2). Architecture flag: resume-pinned; --init-from may ADD it to a checkpoint "
        "trained without language (the language projection then starts fresh).",
    )
    p.add_argument(
        "--language-max-length",
        type=int,
        default=64,
        help="Tokenizer truncation length for the language command.",
    )
    p.add_argument(
        "--language-token-layer",
        type=int,
        default=0,
        help="Word tokens: > 0 also feeds the encoder's layer-L per-token hidden states "
        "(shared LayerNorm + Linear, padding-masked) to the task encoder after the sentence "
        "token; they are dropped again before the DiT. 0 = sentence token only (baseline). "
        "Requires --language-encoder. Architecture flag: resume-pinned.",
    )
    p.add_argument(
        "--paraphrases",
        type=Path,
        default=None,
        help="JSON paraphrase file keyed by dataset task string (see hsg.data.load_paraphrases): "
        "'train' paraphrases are drawn per sample during training, 'heldout' ones score "
        "val_para (unseen phrasings). Requires --language-encoder.",
    )
    # Episode task filter — train on a task subset of a mixed dataset (e.g. separate
    # Pick / Place models from one recording: --task-filter '^Pick' / '^Place').
    p.add_argument(
        "--task-filter",
        default=None,
        help="Case-insensitive regex over each episode's language instruction(s); only "
        "matching episodes enter train AND val. Stored in the checkpoint config.",
    )
    # Feature subset — single-arm (or otherwise reduced) training.
    p.add_argument(
        "--state-action-dims",
        type=int,
        nargs="*",
        default=None,
        help="Keep only these indices of observation.state AND action (original layout; "
        "state/action share it). All other dim flags (--delta-action-dims etc.) are then "
        "in the SLICED space. e.g. right-arm-only EEF: 7 8 9 10 11 12 13",
    )
    p.add_argument(
        "--image-keys",
        nargs="*",
        default=None,
        help="Keep only these camera features (dropped cameras are never decoded). "
        "e.g. observation.images.cam_wrist_right",
    )
    p.add_argument(
        "--delta-rotation-dims",
        type=int,
        nargs="*",
        default=None,
        help="EEF axis-angle dims ([rx,ry,rz] triplets) whose delta is the SO(3) relative "
        "rotation (hsg.rotation) instead of subtraction. Default: auto = action dims named *_rx/_ry/_rz "
        "(empty on joint-space datasets). Requires the per-horizon delta norm.",
    )
    p.add_argument(
        "--delta-norm-mode",
        choices=["per_horizon", "global"],
        default="per_horizon",
        help="Delta normalization: 'per_horizon' (default) = per-(offset,dim) quantile scale + "
        "noise floor (early steps not under-resolved); 'global' = legacy single pooled std.",
    )
    p.add_argument(
        "--delta-norm-quantile",
        type=float,
        nargs=2,
        default=(0.01, 0.99),
        metavar=("Q_LOW", "Q_HIGH"),
        help="Per-horizon quantiles for the robust delta scale (default 0.01 0.99).",
    )
    # Discrete gripper head — predict gripper/trigger dims with a separate binary (BCE) head
    # instead of the continuous flow (removes bimodal mode-switching vibration).
    p.add_argument(
        "--gripper-head",
        action="store_true",
        help="Split gripper/trigger dims into a separate obs-only binary head.",
    )
    p.add_argument(
        "--gripper-dims",
        type=int,
        nargs="*",
        default=None,
        help="Override gripper action indices (default: auto = every 'trigger'/'gripper' dim).",
    )
    p.add_argument(
        "--gripper-loss-weight", type=float, default=0.2, help="BCE weight λ for the gripper head."
    )
    p.add_argument(
        "--rf-num-sample-steps",
        type=int,
        default=8,
        help="Number of Euler integration steps for rectified-flow inference sampling.",
    )
    p.add_argument(
        "--rf-beta-alpha",
        type=float,
        default=1.0,
        help="α for the Beta(α, β) timestep distribution used during RF training.",
    )
    p.add_argument(
        "--rf-beta-beta",
        type=float,
        default=1.5,
        help=(
            "β for the Beta(α, β) timestep distribution. (1, 1) = uniform. "
            "(1, 1.5) mildly emphasises t≈0 to improve the first Euler step at sampling."
        ),
    )
    # Optimization
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4, help="lr for all trainable non-DiT params.")
    p.add_argument("--lr-backbone", type=float, default=1e-5, help="lr for DINOv3 (only if unfrozen).")
    p.add_argument(
        "--lr-dit",
        type=float,
        default=None,
        help="Separate lr for the DiT action expert. If omitted, falls back to --lr.",
    )
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip-norm", type=float, default=10.0)
    # Weight EMA (on by default; evaluated + saved as the deployed weights).
    p.add_argument("--no-ema", action="store_true", help="Disable weight EMA (on by default).")
    p.add_argument(
        "--ema-decay",
        type=float,
        default=0.999,
        help="EMA decay. Time-constant ~1/(1-decay) steps; keep small vs total steps "
        "(0.999 ≈ 1k) for short runs, else EMA lags into early weights.",
    )
    # Logging / checkpointing / resume
    p.add_argument("--out", type=Path, default=Path("outputs/train/base_dit"))
    p.add_argument("--log-freq", type=int, default=50)
    p.add_argument("--ckpt-freq", type=int, default=5000)
    p.add_argument("--device", default=None, help="cuda / mps / cpu. Auto-detect if omitted.")
    p.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to a checkpoint dir (e.g. outputs/train/base_dit/step_0010000) to resume from.",
    )
    p.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help=(
            "Fine-tune: initialise the policy WEIGHTS from this checkpoint dir, then train "
            "as a new run (step 0, fresh optimizer, this run's dataset/normalization stats). "
            "Architecture args are taken from the checkpoint. Heatmap heads follow this "
            "run's --heatmap-cameras (missing heads are freshly initialised, extra ones "
            "dropped). Mutually exclusive with --resume."
        ),
    )
    p.add_argument(
        "--logger",
        choices=["none", "tensorboard", "wandb"],
        default="none",
        help="Metric backend.",
    )
    p.add_argument("--wandb-project", default="habilis-brain-0-light")
    p.add_argument("--wandb-name", default=None)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Distributed (DDP) helpers — plain single-process runs are the no-op default.
# Launch multi-GPU with:  torchrun --standalone --nproc-per-node=N -m hsg.train ...
# (per-GPU batch = --batch-size; global batch = N × --batch-size)
# ---------------------------------------------------------------------------


def ddp_active() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def ddp_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def ddp_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_main_process() -> bool:
    return ddp_rank() == 0


def ddp_setup(device_arg: str | None) -> str:
    """Init the process group under torchrun and return this rank's device string.

    Single-process (no torchrun env): plain device autodetection, no group. NCCL for
    cuda (one GPU per rank via LOCAL_RANK), gloo otherwise (CPU smoke tests).
    """
    base = device_arg or autodetect_device()
    if not ddp_active():
        return base
    backend = "nccl" if base.startswith("cuda") else "gloo"
    dist.init_process_group(backend=backend)
    if backend == "nccl":
        torch.cuda.set_device(ddp_local_rank())
        return f"cuda:{ddp_local_rank()}"
    return base


def ddp_barrier() -> None:
    if ddp_active() and dist.is_initialized():
        dist.barrier()


def ddp_broadcast_obj(obj, src: int = 0):
    """Broadcast a picklable object from ``src`` to every rank (identity if not DDP)."""
    if not (ddp_active() and dist.is_initialized()):
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=src)
    return box[0]


def _silence_stdout_on_nonmain() -> None:
    """Non-main ranks run the exact same script — mute their print()s so the console
    and log files carry ONE copy of every message (rank 0's). Exceptions/stderr are
    untouched, so crashes on any rank stay visible."""
    builtins.print = lambda *a, **k: None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def autodetect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_features(features: dict) -> tuple[dict, dict]:
    from lerobot.configs.types import FeatureType

    output = {k: v for k, v in features.items() if v.type is FeatureType.ACTION}
    input_ = {k: v for k, v in features.items() if k not in output}
    return input_, output


def to_device(batch: dict, device: str) -> dict:
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


class _Logger:
    def log(self, metrics: dict[str, float], step: int) -> None: ...
    def close(self) -> None: ...


class _TensorBoardLogger(_Logger):
    def __init__(self, log_dir: Path):
        from torch.utils.tensorboard import SummaryWriter

        self.writer = SummaryWriter(log_dir=str(log_dir))

    def log(self, metrics: dict[str, float], step: int) -> None:
        for k, v in metrics.items():
            self.writer.add_scalar(k, v, step)

    def close(self) -> None:
        self.writer.close()


class _WandbLogger(_Logger):
    def __init__(self, project: str, name: str | None, log_dir: Path, config: dict):
        import wandb

        self.wandb = wandb
        wandb.init(project=project, name=name, dir=str(log_dir), config=config)

    def log(self, metrics: dict[str, float], step: int) -> None:
        self.wandb.log(metrics, step=step)

    def close(self) -> None:
        self.wandb.finish()


def make_logger(kind: str, log_dir: Path, args: argparse.Namespace) -> _Logger:
    if kind == "tensorboard":
        return _TensorBoardLogger(log_dir / "tb")
    if kind == "wandb":
        cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        return _WandbLogger(args.wandb_project, args.wandb_name, log_dir, cfg)
    return _Logger()


# ---------------------------------------------------------------------------
# Dataset construction with train/val split
# ---------------------------------------------------------------------------


def _split_episodes(all_eps: list[int], val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Hold out the last `val_fraction` of episodes (deterministic given seed)."""
    if val_fraction <= 0 or len(all_eps) < 2:
        return list(all_eps), []
    rng = random.Random(seed)
    shuffled = list(all_eps)
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * val_fraction)))
    train, val = shuffled[:-n_val], shuffled[-n_val:]
    return sorted(train), sorted(val)


def build_train_val_datasets(args: argparse.Namespace) -> tuple:
    """Returns (train_ds, val_ds, info). val_ds is None when val_fraction == 0."""
    ep_df = _load_episodes_meta(args.root)
    if args.minutes > 0:
        with open(args.root / "meta" / "info.json") as f:
            fps = int(json.load(f)["fps"])
        candidate = pick_episodes_for_duration(
            ep_df,
            fps=fps,
            max_seconds=args.minutes * 60,
            selection=args.episode_selection,
            seed=args.seed,
        )
    else:
        candidate = sorted(int(e) for e in ep_df["episode_index"])

    # Task filter — BEFORE the train/val split so both sides hold only matching episodes.
    if getattr(args, "task_filter", None):
        pat = re.compile(args.task_filter, re.IGNORECASE)
        task_map = {}
        for e, t in zip(ep_df["episode_index"], ep_df["tasks"], strict=True):
            tasks = [t] if isinstance(t, str) else list(t)
            task_map[int(e)] = [str(x) for x in tasks]
        before = len(candidate)
        candidate = [e for e in candidate if any(pat.search(x) for x in task_map.get(e, []))]
        if not candidate:
            raise ValueError(f"--task-filter {args.task_filter!r} matched no episodes")
        print(f"[train] task filter {args.task_filter!r}: kept {len(candidate)}/{before} episodes")

    if getattr(args, "episodes_file", None):
        with open(args.episodes_file) as f:
            wanted = sorted({int(e) for e in json.load(f)})
        before = len(candidate)
        cand_set = set(candidate)
        missing = [e for e in wanted if e not in cand_set]
        candidate = [e for e in wanted if e in cand_set]
        if not candidate:
            raise ValueError(f"--episodes-file {args.episodes_file} selected no episodes")
        print(
            f"[train] episodes-file {args.episodes_file}: kept {len(candidate)}/{before} episodes"
            + (f" (WARNING: {len(missing)} listed indices absent from the dataset)" if missing else "")
        )

    train_eps, val_eps = _split_episodes(candidate, args.val_fraction, args.seed)

    kwargs = dict(root=args.root, chunk_size=args.chunk_size)
    # Feature subset (e.g. right-arm-only): every dim flag below is then in the SLICED
    # space; offline stats read the ORIGINAL parquet columns via _orig_dims mapping.
    sad = [int(i) for i in (args.state_action_dims or [])]
    if sad:
        kwargs["state_action_dims"] = sad
        print(f"[train] state/action subset: dims={sad}")
    if args.image_keys is not None:
        kwargs["image_keys"] = list(args.image_keys)
        print(f"[train] image subset: {list(args.image_keys)}")

    def _orig_dims(dims_sliced: list[int]) -> list[int]:
        return [sad[i] for i in dims_sliced] if sad else dims_sliced

    warp = float(getattr(args, "time_warp_gamma", 0.0) or 0.0)
    warp_slope = float(getattr(args, "time_warp_slope", 0.0) or 0.0)
    # The cap only exists in slope mode — zeroed otherwise so the CLI default (3.0) never
    # leaks into gamma-mode/unwarped checkpoints (config validation rejects it there).
    warp_cap = float(getattr(args, "time_warp_max_speed", 0.0) or 0.0) if warp_slope > 0.0 else 0.0
    args.time_warp_max_speed = warp_cap
    warp_hold = float(getattr(args, "time_warp_hold", 0.0) or 0.0) if warp_slope > 0.0 else 0.0
    args.time_warp_hold = warp_hold
    if warp > 1.0 and warp_slope > 0.0:
        raise ValueError("--time-warp-gamma and --time-warp-slope are mutually exclusive.")
    if warp > 1.0:
        kwargs["time_warp_gamma"] = warp
        print(f"[train] time-warp chunk sampling on: gamma={warp} (γx approach → 1x at goal)")
    if warp_slope > 0.0:
        kwargs["time_warp_slope"] = warp_slope
        kwargs["time_warp_max_speed"] = warp_cap
        kwargs["time_warp_hold"] = warp_hold
        print(
            f"[train] time-warp chunk sampling on (remaining ramp): slope={warp_slope}/frame, "
            f"cap={warp_cap if warp_cap > 1.0 else 'none'}, hold={warp_hold:g} frames — "
            "speed = 1 + slope·max(frames left − hold, 0), last hold frames exactly 1x"
        )

    # Heatmap GT — attach to train + val (val also carries GT for a fair aux-loss curve).
    if args.heatmap_cameras:
        heatmap_root = args.heatmap_root or (args.root / "heatmaps")
        kwargs["heatmap_camera_keys"] = list(args.heatmap_cameras)
        kwargs["heatmap_root"] = heatmap_root
        kwargs["heatmap_skip_zero_frames"] = bool(getattr(args, "heatmap_skip_zero_frames", False))
        print(
            f"[train] heatmap aux on: cams={list(args.heatmap_cameras)} root={heatmap_root} "
            f"skip_zero_frames={kwargs['heatmap_skip_zero_frames']}"
        )
    # Delta action — resolve delta dims (default: arm joints) and apply to train + val.
    delta_norm_scale = None  # per-horizon scale h[k,j] (None ⇒ delta off or legacy global)
    if args.delta_action:
        with open(args.root / "meta" / "info.json") as f:
            action_names = json.load(f)["features"]["action"]["names"]
        if sad:
            action_names = [action_names[i] for i in sad]  # auto-resolution in sliced space
        if args.delta_action_dims:
            dims = [int(i) for i in args.delta_action_dims]
        else:
            # Arm joints across naming schemes ("arm_l_joint1", "left_arm_0", ...),
            # excluding grippers/triggers (kept absolute).
            dims = [
                i
                for i, n in enumerate(action_names)
                if "arm" in n.lower() and not any(t in n.lower() for t in ("trigger", "gripper"))
            ]
            if not dims:
                # EEF naming ("left_x", "right_rz", ...): no 'arm' substring — fall back to
                # every non-trigger/gripper dim (pose dims delta, triggers absolute).
                dims = [
                    i
                    for i, n in enumerate(action_names)
                    if not any(t in n.lower() for t in ("trigger", "gripper"))
                ]
                if dims:
                    print("[train] delta auto-dims: no 'arm_*' names — using non-trigger dims (EEF layout)")
        if not dims:
            raise ValueError("--delta-action resolved to no dims (no arm-joint action names?)")
        args.delta_action_dims = dims
        kwargs["delta_action_dims"] = dims
        print(
            f"[train] delta action on: dims={dims} "
            f"({[action_names[i] for i in dims]}); base=current state, gripper/base absolute"
        )
        # EEF axis-angle rotation dims — SO(3) delta instead of subtraction (hsg.rotation).
        if args.delta_rotation_dims is not None:
            rot_dims = [int(i) for i in args.delta_rotation_dims]
        else:
            rot_dims = [
                i for i, n in enumerate(action_names)
                if n.lower().endswith(("_rx", "_ry", "_rz"))
            ]
        args.delta_rotation_dims = rot_dims
        if rot_dims:
            kwargs["delta_rotation_dims"] = rot_dims
            print(
                f"[train] delta rotation (SO(3) axis-angle) dims: {rot_dims} "
                f"({[action_names[i] for i in rot_dims]})"
            )
        # Per-horizon delta normalization scale h[k,j] (per offset k, per delta dim j). Computed
        # once, offline, from the TRAIN episodes; passed to make_dataset (train+val) and baked
        # into the policy config so inference can un-normalize. On resume, reuse the checkpoint's
        # scale (already loaded into args.delta_norm_scale) to avoid a mismatch.
        delta_norm_scale = None
        if args.delta_norm_mode == "per_horizon":
            if args.resume is not None and getattr(args, "delta_norm_scale", None):
                delta_norm_scale = np.asarray(args.delta_norm_scale, dtype=np.float64)
                print(f"[train] delta per-horizon norm: reused from checkpoint {delta_norm_scale.shape}")
            else:
                # DDP: rank 0 computes ONCE and broadcasts. Every rank must normalize with
                # bit-identical h — per-rank recomputation would waste N sweeps and any
                # float divergence would silently mix normalizations across ranks (and
                # mismatch the h stored in the rank-0 checkpoint).
                ph = None
                if is_main_process():
                    # Stats read the raw parquet (ORIGINAL layout) → map sliced dims back.
                    stats = compute_delta_perhorizon_stats(
                        args.root, train_eps, args.chunk_size, _orig_dims(dims),
                        *args.delta_norm_quantile,
                        rotation_dims=_orig_dims(args.delta_rotation_dims),
                        time_warp_gamma=warp,
                        time_warp_slope=warp_slope,
                        time_warp_max_speed=warp_cap,
                        time_warp_hold=warp_hold,
                    )
                    ph = {"h": stats["h"].tolist(), "sigma_noise": stats["sigma_noise"].tolist()}
                ph = ddp_broadcast_obj(ph)
                delta_norm_scale = np.asarray(ph["h"], dtype=np.float64)
                args.delta_norm_scale = ph["h"]
                print(
                    f"[train] delta per-horizon norm on (q={tuple(args.delta_norm_quantile)}): "
                    f"h{delta_norm_scale.shape}  "
                    f"σ_noise={np.array2string(np.asarray(ph['sigma_noise']), precision=4)}\n"
                    f"        h[k=0]={np.array2string(delta_norm_scale[0], precision=4)}\n"
                    f"        h[k={args.chunk_size-1}]={np.array2string(delta_norm_scale[-1], precision=4)}"
                )
            kwargs["delta_norm_scale"] = delta_norm_scale.tolist()
        else:
            args.delta_norm_scale = []
            print("[train] delta norm mode: global (legacy single pooled std)")

    # Discrete gripper head — resolve gripper dims (default: trigger/gripper action dims) and
    # pass to make_dataset (identity stats) + config (builds the head). Disjoint from delta dims.
    if args.gripper_head:
        with open(args.root / "meta" / "info.json") as f:
            g_names = json.load(f)["features"]["action"]["names"]
        if sad:
            g_names = [g_names[i] for i in sad]  # auto-resolution in sliced space
        if args.gripper_dims:
            gdims = [int(i) for i in args.gripper_dims]
        else:
            gdims = [i for i, n in enumerate(g_names)
                     if any(t in n.lower() for t in ("trigger", "gripper"))]
        if not gdims:
            raise ValueError("--gripper-head resolved to no dims (no 'trigger'/'gripper' action names?)")
        args.gripper_dims = gdims
        kwargs["gripper_dims"] = gdims
        print(f"[train] gripper head on: dims={gdims} ({[g_names[i] for i in gdims]}) "
              f"binary BCE, λ={args.gripper_loss_weight}")
    else:
        args.gripper_dims = []

    train_ds, info = make_dataset(episodes=train_eps, **kwargs)
    val_ds = make_dataset(episodes=val_eps, **kwargs)[0] if val_eps else None
    return train_ds, val_ds, info


def wrap_language(args, train_ds, val_ds, info) -> tuple:
    """v3 — choose the command each sample carries. Returns (train_ds, val_ds, extra_val):
    train draws over original + train paraphrases; val keeps the original string; the
    extra val views are ``val_para`` (held-out paraphrases — the offline language-
    generalization monitor) and ``val_swap`` (another task's command — the gap to val shows
    whether the policy uses language at all). No language ⇒ datasets returned untouched."""
    if not getattr(args, "language_encoder", ""):
        if getattr(args, "paraphrases", None):
            raise SystemExit("[train] --paraphrases requires --language-encoder")
        if getattr(args, "language_token_layer", 0):
            raise SystemExit("[train] --language-token-layer requires --language-encoder")
        return train_ds, val_ds, {}
    train_tasks = episode_tasks(args.root, info["_subset"]["episodes"])
    para = None
    if args.paraphrases:
        try:
            para = load_paraphrases(args.paraphrases, dataset_tasks(train_ds))
        except ValueError as e:
            raise SystemExit(f"[train] --paraphrases: {e}") from None
    n_tr = sum(len(para[t]["train"]) for t in train_tasks) if para else 0
    n_ho = sum(len(para[t]["heldout"]) for t in train_tasks) if para else 0
    bare = [t for t in train_tasks if not (para and para[t]["train"])]
    print(
        f"[train] language: encoder={args.language_encoder}"
        + (f" + layer-{args.language_token_layer} word tokens" if getattr(args, "language_token_layer", 0) else "")
        + f"  {len(train_tasks)} task(s), "
        f"{n_tr} train / {n_ho} held-out paraphrases"
        + (f"  ({len(bare)} task(s) without train paraphrases)" if bare else "")
    )
    for t in train_tasks[:20]:
        k = (len(para[t]["train"]), len(para[t]["heldout"])) if para else (0, 0)
        print(f"        {t!r}: +{k[0]} train, {k[1]} held-out")
    train_ds = LanguageWrapper(train_ds, "train", para, tasks=train_tasks)
    extra = {}
    if val_ds is not None:
        base_val = val_ds
        val_ds = LanguageWrapper(base_val, "original", tasks=train_tasks)
        if n_ho:
            extra["val_para"] = LanguageWrapper(base_val, "heldout", para, tasks=train_tasks)
        if len(train_tasks) >= 2:
            extra["val_swap"] = LanguageWrapper(base_val, "swap", tasks=train_tasks)
    return train_ds, val_ds, extra


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


class EMA:
    """Exponential moving average of the trainable weights (PARAMETERS ONLY).

    Buffers are deliberately NOT tracked: HSG-v2 carries no BatchNorm in its own
    modules (LayerNorm/GroupNorm only — no running stats), and the frozen HF DINOv3
    backbone's params/buffers never change during training, so the only buffers in
    the model are constants (e.g. StateTokenizer's integer index tables). Under DDP
    the EMA lives on rank 0 only and shadows the UNWRAPPED module's parameters.
    Use ``store``/``copy_to``/``restore`` to swap EMA weights in for eval/save.
    """

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = float(decay)
        self.p = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        self._bp: dict | None = None

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.p:
                self.p[n].mul_(d).add_(p.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def store(self, model: torch.nn.Module) -> None:
        self._bp = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> None:
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.p:
                p.copy_(self.p[n])

    @torch.no_grad()
    def restore(self, model: torch.nn.Module) -> None:
        if self._bp is None:
            return
        for n, p in model.named_parameters():
            if p.requires_grad and n in self._bp:
                p.copy_(self._bp[n])
        self._bp = None


def save_checkpoint(
    out_dir: Path,
    policy: HSGPolicy,
    preprocessor,
    postprocessor,
    optimizer: torch.optim.Optimizer,
    step: int,
    ema: "EMA | None" = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save the EMA weights as the deployed model (inference loads these); restore the live
    # weights right after so training continues unaffected.
    if ema is not None:
        ema.store(policy)
        ema.copy_to(policy)
    policy.save_pretrained(out_dir)
    if ema is not None:
        ema.restore(policy)
    preprocessor.save_pretrained(out_dir)
    postprocessor.save_pretrained(out_dir)
    torch.save(optimizer.state_dict(), out_dir / "optimizer.pt")
    with open(out_dir / "train_state.json", "w") as f:
        json.dump({"step": int(step)}, f)


def load_checkpoint_policy(resume_dir: Path) -> tuple[HSGPolicy, int]:
    """Load policy weights + step from a checkpoint directory. Optimizer is loaded later."""
    policy = HSGPolicy.from_pretrained(resume_dir)
    with open(resume_dir / "train_state.json") as f:
        step = int(json.load(f)["step"])
    return policy, step


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate(
    policy: HSGPolicy,
    val_loader: DataLoader,
    preprocessor,
    device: str,
    max_batches: int,
    autocast_ctx=None,
) -> dict[str, float]:
    was_training = policy.training
    policy.eval()
    totals: dict[str, float] = {}
    n = 0
    for batch in val_loader:
        batch = preprocessor(batch)
        batch = to_device(batch, device)
        # Same precision as the train forward, so val curves stay comparable.
        with autocast_ctx if autocast_ctx is not None else nullcontext():
            loss, loss_dict = policy.forward(batch)
        totals["loss"] = totals.get("loss", 0.0) + float(loss.item())
        for k, v in loss_dict.items():
            totals[k] = totals.get(k, 0.0) + float(v)
        n += 1
        if max_batches and n >= max_batches:
            break
    if was_training:
        policy.train()
    return {k: v / max(n, 1) for k, v in totals.items()}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def build_config(args, input_features, output_features) -> HSGConfig:
    cfg = HSGConfig(
        input_features=input_features,
        output_features=output_features,
        chunk_size=args.chunk_size,
        n_action_steps=args.n_action_steps or args.chunk_size,
        dinov3_model_id=args.dinov3_model_id,
        dinov3_input_size=args.dinov3_input_size,
        frozen_components=list(args.frozen_components),
        vision_proj_dim=args.vision_proj_dim,
        dit_dim=args.dit_dim,
        dit_num_layers=args.dit_num_layers,
        dit_num_heads=args.dit_num_heads,
        dit_mlp_ratio=args.dit_mlp_ratio,
        rf_num_sample_steps=args.rf_num_sample_steps,
        rf_beta_alpha=args.rf_beta_alpha,
        rf_beta_beta=args.rf_beta_beta,
        obs_kv_mode=args.obs_kv_mode,
        visual_transformer_num_heads=args.visual_transformer_heads,
        visual_transformer_mlp_ratio=args.visual_transformer_mlp_ratio,
        visual_transformer_dropout=args.visual_transformer_dropout,
        state_to_encoder=not args.no_state_to_encoder,
        state_token_dropout=args.state_token_dropout,
        dit_state_condition=args.dit_state_condition,
        heatmap_camera_keys=list(args.heatmap_cameras or []),
        use_heatmap_aux_loss=not args.no_heatmap_aux_loss,
        heatmap_aux_loss_weight=args.heatmap_aux_loss_weight,
        heatmap_skip_zero_frames=bool(getattr(args, "heatmap_skip_zero_frames", False)),
        heatmap_aux_head_type=args.heatmap_aux_head_type,
        norm_type=args.norm_type,
        gn_num_groups=args.gn_num_groups,
        delta_action=args.delta_action,
        delta_action_dims=list(args.delta_action_dims or []),
        delta_norm_scale=list(getattr(args, "delta_norm_scale", []) or []),
        delta_rotation_dims=list(getattr(args, "delta_rotation_dims", None) or []),
        state_action_dims=list(getattr(args, "state_action_dims", None) or []),
        task_filter=str(getattr(args, "task_filter", None) or ""),
        episodes_file=str(getattr(args, "episodes_file", None) or ""),
        time_warp_gamma=float(getattr(args, "time_warp_gamma", 0.0) or 0.0),
        time_warp_slope=float(getattr(args, "time_warp_slope", 0.0) or 0.0),
        time_warp_max_speed=float(getattr(args, "time_warp_max_speed", 0.0) or 0.0),
        time_warp_hold=float(getattr(args, "time_warp_hold", 0.0) or 0.0),
        loss_on_pad=bool(getattr(args, "loss_on_pad", False)),
        qk_norm=bool(getattr(args, "qk_norm", False)),
        language_encoder_id=str(getattr(args, "language_encoder", "") or ""),
        language_max_length=int(getattr(args, "language_max_length", 64) or 64),
        language_token_layer=int(getattr(args, "language_token_layer", 0) or 0),
        paraphrases_file=str(getattr(args, "paraphrases", None) or ""),
        trtc=bool(getattr(args, "trtc", False)),
        trtc_max_delay=int(getattr(args, "trtc_max_delay", 4) or 4),
        trtc_delay_decay=float(getattr(args, "trtc_delay_decay", 0.5) or 0.0),
        pcgrad=bool(getattr(args, "pcgrad", False)),
        gripper_dims=list(getattr(args, "gripper_dims", []) or []),
        gripper_loss_weight=args.gripper_loss_weight,
        optimizer_lr=args.lr,
        optimizer_lr_backbone=args.lr_backbone,
        optimizer_lr_dit=args.lr_dit,
        optimizer_weight_decay=args.weight_decay,
    )
    cfg.device = args.device or autodetect_device()
    return cfg


# ---------------------------------------------------------------------------
# Component freezing / --init-from
# ---------------------------------------------------------------------------


def resolve_frozen_components(args, base: list[str]) -> list[str]:
    """Frozen set for this run: --frozen-components (absolute) if given, else ``base``
    (the default, or the checkpoint's setting on --resume); --unfreeze-dinov3 then drops
    the vision encoder (legacy alias)."""
    if args.frozen_components is not None:
        try:
            frozen = parse_components(args.frozen_components)
        except ValueError as e:
            raise SystemExit(f"[train] --frozen-components: {e}") from None
        if args.unfreeze_dinov3 and VISION_ENCODER in frozen:
            raise SystemExit(
                "[train] --unfreeze-dinov3 conflicts with --frozen-components containing "
                f"{VISION_ENCODER}; drop one of them."
            )
    else:
        frozen = list(base)
    if args.unfreeze_dinov3:
        frozen = [c for c in frozen if c != VISION_ENCODER]
    return frozen


def init_from_arch_pins(ckpt_cfg) -> dict:
    """Architecture-defining args an --init-from run must take from the checkpoint (the
    weights only fit this exact topology). Heatmap heads are deliberately absent: they
    follow the new run's --heatmap-cameras (see load_init_weights). Language is pinned only
    when the checkpoint has it; a checkpoint without language may gain it (v2 → v3)."""
    image_keys = sorted(getattr(ckpt_cfg, "image_features", {}) or {})
    gripper_dims = list(getattr(ckpt_cfg, "gripper_dims", []) or [])
    pins = {
        "chunk_size": ckpt_cfg.chunk_size,
        "dinov3_model_id": ckpt_cfg.dinov3_model_id,
        "dinov3_input_size": ckpt_cfg.dinov3_input_size,
        "vision_proj_dim": ckpt_cfg.vision_proj_dim,
        "dit_dim": ckpt_cfg.dit_dim,
        "dit_num_layers": ckpt_cfg.dit_num_layers,
        "dit_num_heads": ckpt_cfg.dit_num_heads,
        "dit_mlp_ratio": ckpt_cfg.dit_mlp_ratio,
        "obs_kv_mode": ckpt_cfg.obs_kv_mode,
        "visual_transformer_heads": ckpt_cfg.visual_transformer_num_heads,
        "visual_transformer_mlp_ratio": ckpt_cfg.visual_transformer_mlp_ratio,
        "no_state_to_encoder": not ckpt_cfg.state_to_encoder,
        "dit_state_condition": ckpt_cfg.dit_state_condition,
        "norm_type": getattr(ckpt_cfg, "norm_type", "group"),
        "gn_num_groups": getattr(ckpt_cfg, "gn_num_groups", 32),
        "qk_norm": bool(getattr(ckpt_cfg, "qk_norm", False)),
        "gripper_head": bool(gripper_dims),
        "gripper_dims": gripper_dims,
        "image_keys": image_keys or None,
        "state_action_dims": list(getattr(ckpt_cfg, "state_action_dims", []) or []) or None,
        # Action semantics (what the output dims mean) — part of the model contract.
        "delta_action": bool(getattr(ckpt_cfg, "delta_action", False)),
        "delta_action_dims": list(getattr(ckpt_cfg, "delta_action_dims", []) or []),
        "delta_rotation_dims": list(getattr(ckpt_cfg, "delta_rotation_dims", []) or []),
    }
    if getattr(ckpt_cfg, "language_encoder_id", ""):
        pins["language_encoder"] = ckpt_cfg.language_encoder_id
        pins["language_max_length"] = int(getattr(ckpt_cfg, "language_max_length", 64) or 64)
        pins["language_token_layer"] = int(getattr(ckpt_cfg, "language_token_layer", 0) or 0)
    return pins


def pin_init_from_args(args, ckpt_cfg) -> None:
    for name, value in init_from_arch_pins(ckpt_cfg).items():
        current = getattr(args, name, None)
        if current != value:
            print(f"[train] init-from: {name} = {value!r} from checkpoint (run args had {current!r})")
        setattr(args, name, value)


_HEATMAP_PREFIX = "model.heatmap_aux_heads."
# v3: language modules may be ADDED on --init-from (a v2 checkpoint has none): the frozen
# encoder comes from its HF weights, the projection starts fresh.
_LANGUAGE_PREFIXES = ("model.lang_encoder.", "model.lang_proj.", "model.lang_tok_proj.")


def load_init_weights(policy: HSGPolicy, ckpt_dir: Path) -> None:
    """Load ``ckpt_dir``'s weights into a freshly built policy of the same architecture.

    Everything must match exactly, except heatmap heads: heads present in both (same
    shape) are loaded, heads only in the new run start fresh, heads only in the
    checkpoint are dropped. Raises SystemExit with the offending keys otherwise.
    """
    from safetensors.torch import load_file

    path = ckpt_dir / "model.safetensors"
    if not path.is_file():
        raise SystemExit(f"[train] --init-from: no model.safetensors in {ckpt_dir}")
    src = load_file(str(path), device="cpu")
    own = policy.state_dict()
    missing = [k for k in own if k not in src]
    unexpected = [k for k in src if k not in own]
    mismatched = [k for k in own if k in src and tuple(own[k].shape) != tuple(src[k].shape)]
    lang_added = [k for k in missing if k.startswith(_LANGUAGE_PREFIXES)]
    bad = [
        k
        for k in missing + unexpected + mismatched
        if not k.startswith(_HEATMAP_PREFIX) and k not in lang_added
    ]
    if bad:
        detail = []
        for k in bad[:10]:
            if k in mismatched:
                detail.append(f"{k}: checkpoint {tuple(src[k].shape)} vs model {tuple(own[k].shape)}")
            elif k in missing:
                detail.append(f"{k}: not in checkpoint")
            else:
                detail.append(f"{k}: not in model")
        more = f" (+{len(bad) - 10} more)" if len(bad) > 10 else ""
        # Details first, summary LAST: consoles often show only the tail of the output.
        raise SystemExit(
            "  " + "\n  ".join(detail) + (f"\n  ...{more}" if more else "") + "\n"
            f"[train] --init-from: checkpoint {ckpt_dir} does not fit this model "
            f"({len(bad)} mismatching weights, listed above)"
        )
    policy.load_state_dict({k: v for k, v in src.items() if k in own and k not in mismatched}, strict=False)

    def _heads(keys):
        return sorted({k[len(_HEATMAP_PREFIX):].split(".", 1)[0] for k in keys if k.startswith(_HEATMAP_PREFIX)})

    loaded = _heads(k for k in own if k in src and k not in mismatched)
    fresh = _heads(missing + mismatched)
    dropped = sorted(set(_heads(unexpected)) - set(loaded) - set(fresh))
    print(f"[train] init-from: loaded weights from {path}")
    if lang_added:
        print(
            "[train] init-from: language modules not in checkpoint — encoder from its "
            "pretrained weights, projection freshly initialised"
        )
    if loaded:
        print(f"[train] init-from: heatmap heads loaded from checkpoint: {loaded}")
    if fresh:
        print(f"[train] init-from: heatmap heads freshly initialised (not in checkpoint): {fresh}")
    if dropped:
        print(
            f"[train] init-from: WARNING checkpoint heatmap heads dropped (not in this run's "
            f"--heatmap-cameras): {dropped}"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    # DataLoader workers pass tensors over file descriptors by default; combined with the
    # per-episode heatmap mmaps this exhausts the fd budget on long runs ("Too many open
    # files"). The file_system strategy trades fds for /dev/shm files.
    torch.multiprocessing.set_sharing_strategy("file_system")
    args = parse_args()
    # DDP: resolve this rank's device (and init the process group) BEFORE anything else;
    # non-main ranks are muted so the console carries exactly one copy of every message.
    device = ddp_setup(args.device)
    args.device = device
    is_main = is_main_process()
    if not is_main:
        _silence_stdout_on_nonmain()
    # Per-rank seed offset: model init is overridden by DDP's rank-0 broadcast anyway,
    # and stochastic augmentation (state-token dropout, RF timesteps/noise) SHOULD
    # decorrelate across ranks.
    seed_everything(args.seed + ddp_rank())
    args.out.mkdir(parents=True, exist_ok=True)

    if args.resume is not None and args.init_from is not None:
        raise SystemExit(
            "[train] --resume and --init-from are mutually exclusive: --resume continues a "
            "run (step, optimizer, data), --init-from starts a new run from its weights."
        )

    # Fine-tune: take the architecture from the checkpoint; everything else is this run's.
    if args.init_from is not None:
        from lerobot.configs.policies import PreTrainedConfig

        if not (args.init_from / "config.json").is_file():
            raise SystemExit(f"[train] --init-from: no config.json in {args.init_from}")
        pin_init_from_args(args, PreTrainedConfig.from_pretrained(str(args.init_from)))

    # Frozen components (validated before the slow dataset build). On resume the
    # checkpoint's setting is the base; the CLI may still change it.
    ckpt_frozen = None
    if args.resume is not None:
        from lerobot.configs.policies import PreTrainedConfig

        ckpt_frozen = list(PreTrainedConfig.from_pretrained(str(args.resume)).frozen_components)
    args.frozen_components = resolve_frozen_components(
        args, ckpt_frozen if ckpt_frozen is not None else list(DEFAULT_FROZEN)
    )

    # When resuming, align dataset-shaping args with the checkpoint config.
    if args.resume is not None:
        from lerobot.configs.policies import PreTrainedConfig

        ckpt_cfg = PreTrainedConfig.from_pretrained(str(args.resume))
        args.chunk_size = ckpt_cfg.chunk_size
        args.obs_kv_mode = getattr(ckpt_cfg, "obs_kv_mode", "shared")
        args.delta_action = getattr(ckpt_cfg, "delta_action", False)
        args.delta_action_dims = list(getattr(ckpt_cfg, "delta_action_dims", []) or [])
        args.delta_norm_scale = list(getattr(ckpt_cfg, "delta_norm_scale", []) or [])
        args.delta_rotation_dims = list(getattr(ckpt_cfg, "delta_rotation_dims", []) or [])
        args.state_action_dims = list(getattr(ckpt_cfg, "state_action_dims", []) or []) or None
        ckpt_cams = sorted(getattr(ckpt_cfg, "image_features", {}) or {})
        args.image_keys = ckpt_cams if ckpt_cams else None
        args.task_filter = getattr(ckpt_cfg, "task_filter", "") or None
        # episodes_file stores an ABSOLUTE path — on a host migration the pinned path no
        # longer exists, so an explicitly passed --episodes-file wins; otherwise inherit.
        args.episodes_file = (
            getattr(args, "episodes_file", None) or getattr(ckpt_cfg, "episodes_file", "") or None
        )
        args.time_warp_gamma = float(getattr(ckpt_cfg, "time_warp_gamma", 0.0) or 0.0)
        args.time_warp_slope = float(getattr(ckpt_cfg, "time_warp_slope", 0.0) or 0.0)
        args.time_warp_max_speed = float(getattr(ckpt_cfg, "time_warp_max_speed", 0.0) or 0.0)
        args.time_warp_hold = float(getattr(ckpt_cfg, "time_warp_hold", 0.0) or 0.0)
        args.loss_on_pad = bool(getattr(ckpt_cfg, "loss_on_pad", False))
        args.qk_norm = bool(getattr(ckpt_cfg, "qk_norm", False))  # architecture — must match
        args.language_encoder = str(getattr(ckpt_cfg, "language_encoder_id", "") or "")  # architecture
        args.language_max_length = int(getattr(ckpt_cfg, "language_max_length", 64) or 64)
        args.language_token_layer = int(getattr(ckpt_cfg, "language_token_layer", 0) or 0)
        # Like episodes_file: an explicitly passed --paraphrases wins, otherwise inherit.
        args.paraphrases = getattr(args, "paraphrases", None) or (
            Path(ckpt_cfg.paraphrases_file) if getattr(ckpt_cfg, "paraphrases_file", "") else None
        )
        # TRTC is NOT hard-pinned: enabling it on a resume is the paper's fine-tune recipe
        # (same weights, new conditioning). Only inherit when the flag wasn't given.
        if not getattr(args, "trtc", False):
            args.trtc = bool(getattr(ckpt_cfg, "trtc", False))
            args.trtc_max_delay = int(getattr(ckpt_cfg, "trtc_max_delay", 8) or 8)
            args.trtc_delay_decay = float(getattr(ckpt_cfg, "trtc_delay_decay", 0.0) or 0.0)
        args.gripper_head = bool(getattr(ckpt_cfg, "gripper_dims", []) or [])
        args.gripper_dims = list(getattr(ckpt_cfg, "gripper_dims", []) or [])
        # Heatmap head topology must match the checkpoint or state_dict load fails.
        args.heatmap_cameras = list(getattr(ckpt_cfg, "heatmap_camera_keys", []) or [])
        args.heatmap_aux_head_type = getattr(ckpt_cfg, "heatmap_aux_head_type", "conv")
        args.heatmap_skip_zero_frames = bool(getattr(ckpt_cfg, "heatmap_skip_zero_frames", False))
        args.norm_type = getattr(ckpt_cfg, "norm_type", "group")
        print(
            f"[train] resume: pinned --chunk-size={args.chunk_size} "
            f"obs_kv_mode={args.obs_kv_mode} delta_action={args.delta_action} "
            f"heatmap_cameras={args.heatmap_cameras} to checkpoint values"
        )

    # ----- Dataset -----
    train_ds, val_ds, info = build_train_val_datasets(args)
    train_ds, val_ds, extra_val_ds = wrap_language(args, train_ds, val_ds, info)
    try:  # 0.4.3 location; 0.5.x moved it to feature_utils
        from lerobot.datasets.utils import dataset_to_policy_features
    except ImportError:
        from lerobot.datasets.feature_utils import dataset_to_policy_features

    ds_features = dataset_to_policy_features(train_ds.features)
    input_features, output_features = split_features(ds_features)

    subset = info["_subset"]
    print(
        f"[train] dataset: {subset['num_frames']} frames "
        f"({subset['duration_seconds'] / 60:.1f} min train) "
        f"+ val episodes: {len(val_ds) if val_ds is not None else 0} samples"
    )
    print(f"[train] input features:  {sorted(input_features)}")
    print(f"[train] output features: {sorted(output_features)}")

    # ----- Policy + processors (fresh or resumed) -----
    start_step = 0
    if args.resume is not None:
        print(f"[train] resuming from {args.resume}")
        policy, start_step = load_checkpoint_policy(args.resume)
        cfg = policy.config
        cfg.device = args.device or autodetect_device()
        # TRTC is a TRAINING-BEHAVIOR flag, not architecture: a resume takes the policy
        # config wholesale from the checkpoint, which would silently drop a --trtc given on
        # the command line — the paper's fine-tune recipe (enable prefix conditioning on an
        # existing checkpoint) needs it applied to the LOADED config. Saved checkpoints then
        # carry trtc=True so serving can verify the model was prefix-trained.
        if bool(getattr(args, "trtc", False)):
            # Apply the CLI TRTC settings even when the checkpoint already has trtc=True —
            # re-fine-tuning with a different delay distribution is a supported recipe.
            cfg.trtc = True
            cfg.trtc_max_delay = int(getattr(args, "trtc_max_delay", 4) or 4)
            cfg.trtc_delay_decay = float(getattr(args, "trtc_delay_decay", 0.5) or 0.0)
        # Same reasoning for --pcgrad (training-behavior flag, recorded for provenance).
        if bool(getattr(args, "pcgrad", False)):
            cfg.pcgrad = True
        policy.to(cfg.device)
    else:
        cfg = build_config(args, input_features, output_features)
        policy = HSGPolicy(cfg)
        if args.init_from is not None:
            load_init_weights(policy, args.init_from)
        policy.to(cfg.device)
    # Freeze before DDP wraps the module (DDP hooks only trainable params) and before the
    # optimizer / EMA collect parameters.
    missing_components = policy.set_frozen_components(args.frozen_components)
    if missing_components:
        print(
            f"[train] note: frozen component(s) not in this model, ignored: {missing_components}"
        )
    try:
        assert_trainable(policy)
    except ValueError as e:
        raise SystemExit(f"[train] {e}") from None
    print(frozen_summary(policy))
    policy.train()

    # DDP wrap — gradients all-reduce in backward. broadcast_buffers=False: HSG-v2 has
    # no BatchNorm (our modules are LayerNorm/GroupNorm; the frozen HF DINOv3 is
    # constant), so the only buffers are constants and per-forward buffer broadcasts
    # would only add collectives — this also lets rank 0 run eval forwards on the
    # UNWRAPPED `policy` while the other ranks wait at a barrier.
    train_model: torch.nn.Module = policy
    if ddp_active():
        if getattr(args, "pcgrad", False):
            # Two backwards per step re-fire the DDP reducer hooks ("variable ready twice");
            # supporting it needs no_sync + manual all-reduce — not wired up yet.
            raise NotImplementedError("--pcgrad supports single-process training only (no DDP)")
        from torch.nn.parallel import DistributedDataParallel as DDP

        train_model = DDP(
            policy,
            device_ids=[ddp_local_rank()] if cfg.device.startswith("cuda") else None,
            broadcast_buffers=False,
        )
        print(
            f"[train] DDP on: world_size={dist.get_world_size()} backend={dist.get_backend()} "
            f"(global batch = {dist.get_world_size()} x {args.batch_size}; wandb/EMA/ckpt on rank 0)"
        )

    print(
        f"[train] device={cfg.device}  backbone=dinov3({cfg.dinov3_model_id})  "
        f"frozen_components={cfg.frozen_components}  vision_proj_dim={cfg.vision_proj_dim}\n"
        f"        dit: dim={cfg.dit_dim} layers={cfg.dit_num_layers} heads={cfg.dit_num_heads}  "
        f"rf_steps={cfg.rf_num_sample_steps}  start_step={start_step}\n"
        f"        v2:  obs_kv_mode={cfg.obs_kv_mode}  state_to_encoder={cfg.state_to_encoder} "
        f"(token_dropout={cfg.state_token_dropout})  dit_state_condition={cfg.dit_state_condition}"
    )

    # Mixed precision — bf16 autocast on the forward/loss only; backward, optimizer,
    # EMA and checkpoints stay fp32 (no GradScaler: bf16 has fp32's exponent range).
    use_bf16 = args.precision == "bf16" and str(cfg.device).startswith("cuda")
    if args.precision == "bf16" and not use_bf16:
        print("[train] --precision bf16 requested but device is not CUDA — using fp32")
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else None
    print(f"[train] precision: {'bf16 autocast (fp32 master/optimizer/EMA)' if use_bf16 else 'fp32'}")
    if getattr(cfg, "loss_on_pad", False):
        print("[train] loss-on-pad: padded chunk tail INCLUDED in rf/gripper losses (hold + end signal)")
    if getattr(cfg, "qk_norm", False):
        print("[train] qk-norm: per-head RMSNorm on attention Q/K (encoder + DiT self/cross)")
    if getattr(cfg, "trtc", False):
        _decay = float(getattr(cfg, "trtc_delay_decay", 0.0) or 0.0)
        _dist = (
            f"P(d)∝{_decay}^d over {{0..{cfg.trtc_max_delay}}}"
            if 0.0 < _decay < 1.0
            else f"d~Unif{{0..{cfg.trtc_max_delay}}}"
        )
        print(
            f"[train] trtc: training-time RTC — clean GT prefix {_dist} "
            "(per-token t=1), RF loss on postfix only"
        )
    if getattr(args, "pcgrad", False):
        print(
            "[train] pcgrad: heatmap aux gradient projected off the action gradient on "
            "conflict (asymmetric; action update untouched)"
        )

    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=train_ds.meta.stats)

    # ----- Optimizer (+ resume state) -----
    optim_params = policy.get_optim_params()
    optimizer = torch.optim.AdamW(optim_params, lr=cfg.optimizer_lr, weight_decay=cfg.optimizer_weight_decay)
    if args.resume is not None:
        opt_state = args.resume / "optimizer.pt"
        if ckpt_frozen is not None and set(ckpt_frozen) != set(cfg.frozen_components):
            # Param groups changed shape — the saved AdamW moments no longer line up.
            print(
                f"[train] warning: frozen components changed on resume ({ckpt_frozen} -> "
                f"{cfg.frozen_components}); starting the optimizer fresh"
            )
        elif opt_state.exists():
            optimizer.load_state_dict(torch.load(opt_state, map_location=cfg.device))
            print(f"[train] loaded optimizer state from {opt_state}")
        else:
            print(f"[train] warning: {opt_state} not found, starting optimizer fresh")

    # ----- Weight EMA (eval + checkpoints use EMA weights) -----
    # DDP: rank 0 ONLY. Gradients are identical after all-reduce, so per-rank EMAs would
    # be redundant (and can drift bitwise over 100k+ steps); only rank 0 evaluates and
    # saves, so only rank 0 needs the shadow copy. Shadows the UNWRAPPED module.
    ema = None if (args.no_ema or not is_main) else EMA(policy, args.ema_decay)
    if ema is not None:
        print(f"[train] EMA on (decay={args.ema_decay}, rank 0); eval logs live + EMA, checkpoints save EMA weights")
    best_val = float("inf")

    # ----- Data loaders -----
    # DDP: DistributedSampler shards the TRAIN set across ranks (data parallel); val
    # stays a plain loader because only rank 0 evaluates (EMA lives there).
    common = dict(num_workers=args.num_workers, pin_memory=device != "cpu", persistent_workers=args.num_workers > 0)
    train_sampler = None
    if ddp_active():
        from torch.utils.data.distributed import DistributedSampler

        train_sampler = DistributedSampler(train_ds, shuffle=True, seed=args.seed, drop_last=True)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=(train_sampler is None),
        sampler=train_sampler, drop_last=True, **common,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False, **common)
        if val_ds is not None
        else None
    )
    # v3 language views (val_para / val_swap): scored with the selection weights (EMA when
    # on). Non-persistent workers — they only run at val time.
    extra_val_loaders = {
        name: DataLoader(
            ds, batch_size=args.batch_size, shuffle=False, drop_last=False,
            num_workers=args.num_workers, pin_memory=device != "cpu", persistent_workers=False,
        )
        for name, ds in extra_val_ds.items()
    }

    def eval_extra(prefix_note: str = "") -> tuple[dict, str]:
        metrics, parts = {}, []
        for name, loader in extra_val_loaders.items():
            res = evaluate(policy, loader, preprocessor, cfg.device, args.val_max_batches, amp_ctx)
            metrics.update({f"{name}/{k}": v for k, v in res.items()})
            parts.append(f"{name}{prefix_note} loss={res.get('loss', float('nan')):.4f}")
        return metrics, " | ".join(parts)

    if getattr(args, "eval_only", False):
        if args.resume is None or val_loader is None:
            raise SystemExit("--eval-only needs --resume <ckpt> and a val split (--val-fraction > 0)")
        # Checkpoints store EMA weights, so this scores the same model the training-time
        # val_ema line reported.
        res = evaluate(policy, val_loader, preprocessor, cfg.device, args.val_max_batches, amp_ctx)
        print(f"[eval] {args.resume} step={start_step} " + " ".join(f"{k}={v:.5f}" for k, v in res.items()))
        if extra_val_loaders:
            _, msg = eval_extra()
            print(f"[eval] {msg}")
        return 0

    # ----- Logger + run_args (rank 0 only — one wandb run, one args file) -----
    logger = make_logger(args.logger, args.out, args) if is_main else _Logger()
    if is_main:
        with open(args.out / "run_args.json", "w") as f:
            json.dump({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, f, indent=2)

    # ----- Train loop -----
    step = start_step
    running: dict[str, float] = {}
    running_n = 0
    t0 = time.time()
    done = False
    failed = False  # set on an exception: the finally below must not wait at the DDP barrier
    try:
        epoch = 0
        while not done:
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)  # reshuffle shards each pass
            epoch += 1
            for batch in train_loader:
                batch = preprocessor(batch)
                batch = to_device(batch, cfg.device)

                if args.pcgrad:
                    # Asymmetric PCGrad (AFP App. A): two backwards — action (rf+gripper)
                    # first, heatmap aux second; when the aux gradient opposes the action
                    # gradient (negative dot over the full parameter vector), keep only its
                    # component orthogonal to the action direction. The action gradient is
                    # NEVER modified; the final gradient is g_act + g_aux(_projected).
                    with amp_ctx if amp_ctx is not None else nullcontext():
                        loss, loss_dict, (loss_act, loss_aux) = train_model(batch, return_parts=True)
                    optimizer.zero_grad(set_to_none=True)
                    if loss_aux is None:
                        loss_act.backward()
                    else:
                        loss_act.backward(retain_graph=True)
                        g_act = {
                            p: p.grad.detach().clone()
                            for p in policy.parameters()
                            if p.grad is not None
                        }
                        optimizer.zero_grad(set_to_none=True)
                        loss_aux.backward()
                        dot = sum(
                            (p.grad * g).sum() for p, g in g_act.items() if p.grad is not None
                        )
                        act_n2 = sum((g * g).sum() for g in g_act.values())
                        aux_n2 = sum(
                            (p.grad * p.grad).sum()
                            for p in policy.parameters()
                            if p.grad is not None
                        )
                        cos = float(dot / (act_n2.sqrt() * aux_n2.sqrt()).clamp_min(1e-12))
                        conflict = float(dot < 0)
                        if dot < 0:
                            coef = dot / act_n2.clamp_min(1e-12)
                            for p, g in g_act.items():
                                if p.grad is not None:
                                    p.grad -= coef * g  # strip the conflicting component
                        for p, g in g_act.items():
                            if p.grad is None:
                                p.grad = g.clone()
                            else:
                                p.grad += g
                        running["pcgrad_conflict"] = running.get("pcgrad_conflict", 0.0) + conflict
                        running["grad_cos"] = running.get("grad_cos", 0.0) + cos
                else:
                    with amp_ctx if amp_ctx is not None else nullcontext():
                        loss, loss_dict = train_model(batch)  # DDP wrapper (or the plain policy)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                if args.grad_clip_norm > 0:
                    # PRE-clip total norm — the health signal that says whether clipping is a
                    # dormant safety net (norm ≪ clip) or is actively suppressing a pathology
                    # (norm pinned at the clip value).
                    grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip_norm)
                    running["grad_norm"] = running.get("grad_norm", 0.0) + float(grad_norm)
                optimizer.step()
                if ema is not None:
                    ema.update(policy)

                step += 1
                running["loss"] = running.get("loss", 0.0) + float(loss.item())
                for k, v in loss_dict.items():
                    running[k] = running.get(k, 0.0) + float(v)
                running_n += 1

                if step % args.log_freq == 0:
                    avg = {f"train/{k}": v / running_n for k, v in running.items()}
                    rate = (step - start_step) / max(time.time() - t0, 1e-6)
                    avg["train/step_per_sec"] = rate
                    print(
                        f"[train] step {step:6d} ({rate:.1f} step/s) "
                        + " ".join(f"{k.split('/')[-1]}={v:.4f}" for k, v in avg.items() if "step_per_sec" not in k)
                    )
                    logger.log(avg, step)
                    running, running_n = {}, 0

                if val_loader is not None and args.val_freq > 0 and step % args.val_freq == 0:
                    # Rank 0 only (EMA lives there); eval runs on the UNWRAPPED policy so
                    # no collectives fire, while the other ranks wait at the barrier —
                    # step counters advance in lockstep, so every rank reaches this
                    # branch at the same step.
                    if is_main:
                        val_avg = evaluate(policy, val_loader, preprocessor, cfg.device, args.val_max_batches, amp_ctx)
                        metrics = {f"val/{k}": v for k, v in val_avg.items()}
                        msg = " ".join(f"{k}={v:.4f}" for k, v in val_avg.items())
                        # EMA weights: swap in, evaluate, restore. Best ckpt tracks EMA loss.
                        sel = val_avg.get("loss", float("inf"))
                        if ema is not None:
                            ema.store(policy)
                            ema.copy_to(policy)
                            ema_val = evaluate(policy, val_loader, preprocessor, cfg.device, args.val_max_batches, amp_ctx)
                            if extra_val_loaders:
                                x_metrics, x_msg = eval_extra(" (ema)")
                                metrics.update(x_metrics)
                                msg += " | " + x_msg
                            ema.restore(policy)
                            metrics.update({f"val_ema/{k}": v for k, v in ema_val.items()})
                            msg += " | ema " + " ".join(f"{k}={v:.4f}" for k, v in ema_val.items())
                            sel = ema_val.get("loss", float("inf"))
                        elif extra_val_loaders:
                            x_metrics, x_msg = eval_extra()
                            metrics.update(x_metrics)
                            msg += " | " + x_msg
                        print(f"[val]   step {step:6d}  {msg}")
                        logger.log(metrics, step)
                        if sel < best_val:
                            best_val = sel
                            save_checkpoint(args.out / "best", policy, preprocessor, postprocessor, optimizer, step, ema)
                            print(f"[train] new best (val{'_ema' if ema is not None else ''} loss={sel:.4f}) -> {args.out / 'best'}")
                    ddp_barrier()

                if args.ckpt_freq > 0 and step % args.ckpt_freq == 0:
                    # Rank 0 writes (concurrent writers would corrupt the safetensors);
                    # everyone else waits so the gradient sync points stay aligned.
                    if is_main:
                        ckpt = args.out / f"step_{step:07d}"
                        save_checkpoint(ckpt, policy, preprocessor, postprocessor, optimizer, step, ema)
                        print(f"[train] saved checkpoint -> {ckpt}")
                    ddp_barrier()

                if step >= args.steps:
                    done = True
                    break
    except Exception:
        # Print the cause FIRST: under DDP the other ranks are blocked in a collective, so
        # anything after this point may never be reached if we waited for them.
        # sys.stderr.write, not print/traceback.print_exc: non-main ranks have print() silenced
        # (_silence_stdout_on_nonmain) and traceback.print_exc goes through print().
        failed = True
        sys.stderr.write(f"[train] rank {ddp_rank()} failed:\n{traceback.format_exc()}")
        sys.stderr.flush()
        raise
    finally:
        try:
            if is_main:
                save_checkpoint(args.out / "final", policy, preprocessor, postprocessor, optimizer, step, ema)
            logger.close()
            print(f"[train] done. final policy -> {args.out / 'final'}")
        finally:
            if ddp_active() and dist.is_initialized():
                if failed:
                    # A rank that dies on an exception must NOT wait at the barrier: the other
                    # ranks are inside a training-step collective and never reach it, so the
                    # whole job hung at 100 % GPU with no traceback.
                    # Exiting lets torchrun see the failure and tear down every rank.
                    sys.stderr.write(f"[train] rank {ddp_rank()} failed — skipping the final barrier\n")
                    sys.stderr.flush()
                else:
                    ddp_barrier()
                    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
