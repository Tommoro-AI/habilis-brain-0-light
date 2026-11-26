#!/usr/bin/env python

# Copyright 2024 Tony Z. Zhao and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Configuration for the DINOv3 + DiT action policy (HSG-v2).

v2 reframes the visual transformer as a TASK ENCODER: it consumes the DINOv3
tokens AND the proprioceptive state (joint + gripper, as tokens), and its
per-layer outputs are shared as cross-attention K/V with the DiT action expert.
Because state now enters the encoder, the DiT's AdaLN condition is
timestep-only by default (``dit_state_condition`` re-adds state as an ablation).
The heatmap aux head (optional) and the discrete gripper head read the task
encoder's final-layer tokens, exactly as before.
"""
from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.optim.optimizers import AdamWConfig

from .components import VISION_ENCODER, parse_components


@PreTrainedConfig.register_subclass("hbzl")
@dataclass
class HSGConfig(PreTrainedConfig):
    """Configuration for the DINOv3 + DiT (rectified-flow) action policy.

    Notes on inputs/outputs:
        - At least one "observation.images.*" key is required (multiple keys are
          treated as separate camera views; all must share a spatial shape).
        - "observation.state" (proprioceptive robot state) is optional but expected.
        - "action" is required as an output key.
    """

    # Input / output structure. Default chunk 50 (16 < 30 < 50 on the robot).
    # Safe to change: every saved config.json records chunk_size / n_action_steps
    # explicitly, so older checkpoints keep loading with the chunk they trained with.
    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 50

    # DINOv3 consumes raw [0, 1] images and applies its own ImageNet normalisation
    # internally, so VISUAL normalisation is IDENTITY here.
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # ---- Vision backbone: frozen DINOv3 + simple per-camera projection ----------
    dinov3_model_id: str = "facebook/dinov3-vits16-pretrain-lvd1689m"
    dinov3_input_size: int = 224
    # DEPRECATED alias of "vision_encoder" ∈ frozen_components. Kept (and kept in sync by
    # __post_init__) so checkpoints written before frozen_components existed decode with
    # the same behaviour, and readers that only know this field still see the truth.
    dinov3_freeze: bool = True
    # Channel width of the 1×1 projection applied to every camera's DINOv3 patch
    # grid. The DiT reduces this to ``dit_dim`` at its cross-attention input.
    vision_proj_dim: int = 512

    # ---- DiT action expert (rectified flow) -------------------------------------
    dit_dim: int = 256
    dit_num_layers: int = 6
    dit_num_heads: int = 4
    dit_mlp_ratio: float = 4.0
    rf_num_sample_steps: int = 8
    # Rectified-flow training timestep distribution Beta(α, β). (1, 1) recovers
    # uniform; (1, 1.5) mildly emphasises t ≈ 0 for first-Euler-step learning.
    rf_beta_alpha: float = 1.0
    rf_beta_beta: float = 1.5

    # ---- cross-attention K/V source -------------------------------------
    #   "shared"           — single obs_in_proj, one K/V bag for all DiT blocks.
    #   "per_block_linear" — L independent Linears → per-block K/V (no self-attn).
    #   "transformer"      — L-layer visual transformer over raw DINOv3 tokens →
    #                        per-layer K/V (block i attends to layer i). Replaces the
    #                        per-camera SimpleProjection; obs width = backbone hidden size.
    #                        LayerNorm internally → EMA-clean. Aux heads (heatmap) read its
    #                        final-layer tokens (see below).
    # v2 default = "transformer" (the task encoder). "shared"/"per_block_linear" remain as
    # legacy ablations (no state tokens, no aux heads).
    obs_kv_mode: str = "transformer"
    visual_transformer_num_heads: int | None = None  # None → reuse dit_num_heads
    visual_transformer_mlp_ratio: float = 2.0
    visual_transformer_dropout: float = 0.0

    # ---- v2: Task Encoder --------------------------------------------------------
    # state_to_encoder: inject the proprioceptive state into the visual transformer (task
    # encoder) as extra tokens — one token for the arm joints and one for the gripper dims
    # (``gripper_dims`` entries of the state; separate 2-layer MLP embedders). The DiT then
    # reaches state through the shared per-layer K/V instead of the AdaLN condition.
    # Requires obs_kv_mode="transformer". Breaks checkpoint compat with the legacy architecture (retrain).
    state_to_encoder: bool = True
    # Per-token state dropout (train only): each state token is independently replaced by a
    # learned null token with this probability. Guards against the proprioception shortcut
    # (encoder ignoring vision and extrapolating from state) and doubles as a diagnostic —
    # 0 disables.
    state_token_dropout: float = 0.1
    # Ablation: ALSO feed state into the DiT AdaLN condition (c = MLP(t) + MLP(state), the
    # legacy behavior). v2 default is timestep-only (False). Must be True when
    # state_to_encoder=False, otherwise state would enter the model nowhere.
    dit_state_condition: bool = False

    # ---- v3: language conditioning -------------------------------------------------
    # HF id of a frozen sentence encoder. Non-empty ⇒ the policy takes the language command
    # (batch["task"], one string per sample) and feeds its CLS embedding, projected to
    # dit_dim, to the task encoder as ONE extra token (between the image and the state
    # tokens). Empty ⇒ no language input (v2 behaviour). Requires obs_kv_mode="transformer".
    # ARCHITECTURE field (resume-pinned); the v3 baseline uses
    # "ibm-granite/granite-embedding-30m-english".
    language_encoder_id: str = ""
    # Tokenizer truncation length for the language command.
    language_max_length: int = 64
    # Word tokens: > 0 ALSO feeds the encoder's layer-L per-token hidden states (every real
    # token of the command, through one shared LayerNorm + Linear) to the task encoder,
    # right after the sentence token, with a padding mask in the encoder self-attention.
    # They are task-encoder INPUTS only: the per-layer K/V handed to the DiT and the tokens
    # the aux heads read drop them again, so word information reaches the action expert
    # through the encoder's self-attention (K/V layout = the baseline's). 0 = sentence
    # token only (baseline). ARCHITECTURE field (resume-pinned).
    language_token_layer: int = 0
    # Paraphrase file used at TRAINING time (JSON; see hsg.data.load_paraphrases). Provenance
    # only — the model never reads it.
    paraphrases_file: str = ""

    # ---- Heatmap aux (Hindsight Spatial Guidance) -------------------------------
    # Auxiliary task: predict a per-camera 2D Gaussian heatmap of the target object from the
    # visual transformer's final-layer tokens (regularises the shared representation; NO
    # heatmap input at inference). ONLY supported with obs_kv_mode="transformer" (VT) in this
    # consolidation — shared/per_block_linear intentionally carry no aux head. Empty
    # `heatmap_camera_keys` disables it.
    heatmap_camera_keys: list[str] = field(default_factory=list)
    use_heatmap_aux_loss: bool = True
    heatmap_aux_loss_weight: float = 1.0
    # Aux head style: "conv" (A, default — ConvTranspose decoder + GroupNorm) or "token_mlp"
    # (B, norm-free per-patch 1×1 MLP; inherits the VT's LayerNorm cleanliness under EMA).
    heatmap_aux_head_type: str = "conv"
    # Mask all-zero heatmap GT frames out of the aux loss (dataset-side flag, stored for
    # provenance/resume). Zero frames mix true negatives with detector dropouts (false
    # negatives); aux-only usage needs only the positive localization signal.
    heatmap_skip_zero_frames: bool = False
    # 2D norm used inside the conv aux head. GroupNorm only — HSG-v2 carries no BatchNorm
    # (the frozen HF DINOv3 backbone is untouched and outside our code); EMA tracks
    # parameters only and DDP runs with broadcast_buffers=False.
    norm_type: str = "group"
    gn_num_groups: int = 32

    # ---- Delta action -----------------------------------------------------------
    # Train/predict the listed action dims (arm joints) as deltas relative to the current
    # proprioceptive state; other dims (gripper, base) stay absolute. Dataset applies the
    # value transform + delta normalization stats; inference adds the state back.
    delta_action: bool = False
    delta_action_dims: list[int] = field(default_factory=list)
    # Per-horizon delta normalization scale ``h[k, j]`` (shape ``(chunk_size, len(delta_action_dims))``,
    # column j ↔ delta_action_dims[j]). When NON-EMPTY, the delta target for dim
    # ``delta_action_dims[j]`` at chunk offset k is normalized as ``D̂ = clip(D / h[k,j], -1, 1)``
    # (μ=0) instead of the single pooled std — so early (executed) offsets aren't under-resolved.
    # ``h`` already folds in the measurement-noise floor (h = √(quantile_half² + σ_noise²)).
    # EMPTY ⇒ legacy single-pooled-std delta normalization (via meta.stats). Inference multiplies
    # the model's normalized delta by this h before adding the state back.
    delta_norm_scale: list[list[float]] = field(default_factory=list)
    # EEF axis-angle rotation dims ([rx,ry,rz] triplets, e.g. [3,4,5, 10,11,12] for the
    # 14-dim EEF layout). Their delta is the SO(3) relative rotation
    # (hsg.rotation.delta_axis_angle) instead of subtraction; inference restores with
    # apply_delta_axis_angle. Must be a subset of delta_action_dims; requires the
    # per-horizon delta norm. Empty ⇒ all delta dims are plain subtraction
    # (joint-space datasets).
    delta_rotation_dims: list[int] = field(default_factory=list)
    # Feature subset used at TRAINING time (e.g. right-arm-only): the indices of the
    # ORIGINAL recording's state/action layout that this model consumes/predicts (empty ⇒
    # full layout). Purely informational for the model (its features are already sliced),
    # but REQUIRED by inference adapters to assemble the state in the right order, and by
    # hsg/train.py to pin the dataset subset on resume. All other dim fields
    # (delta_action_dims / delta_rotation_dims / gripper_dims) are in the SLICED space.
    state_action_dims: list[int] = field(default_factory=list)
    # Episode task filter used at TRAINING time (case-insensitive regex over episode
    # language instructions; empty = all episodes). Informational/provenance + pinned on
    # resume — e.g. '^Pick' / '^Place' for separate pick/place models from one recording.
    task_filter: str = ""
    # Curated-episode list used at TRAINING time (JSON file of dataset episode indices;
    # empty = all). Provenance + resume-pinned, like task_filter.
    episodes_file: str = ""
    # Time-warped chunk sampling (phase-dependent speed; see hsg.data.warp_positions):
    # γ raw frames per executed step at the episode start, smoothly down to 1 at the end —
    # executing at the native rate plays the approach ~γx fast and the final alignment 1x.
    # 0/1 = off (plain uniform chunks). Requires per-horizon delta norm; stored in the
    # checkpoint (resume-pinned) — the stats and the wrapper share the same warp code.
    time_warp_gamma: float = 0.0
    # Remaining-ramp variant (mutually exclusive with time_warp_gamma): speed keyed on
    # FRAMES LEFT to the episode end, speed(u) = min(1 + slope·(T−1−u), max_speed) — the
    # same task phase gets the same speed regardless of where the demo started (episodes
    # are collected from heterogeneous start positions). 0 = off. max_speed is the safety
    # cap for outlier-long episodes; ≤ 1 = uncapped, only meaningful when slope > 0.
    time_warp_slope: float = 0.0
    time_warp_max_speed: float = 0.0
    # Unwarped precision tail (remaining-ramp only): the LAST `time_warp_hold` raw frames
    # stay at exactly 1x (frames ≡ executed steps there); the ramp counts remaining frames
    # BEYOND the hold zone. 0 = off. Decouples approach speed (slope/cap) from the
    # guaranteed untouched finish window.
    time_warp_hold: float = 0.0
    # Train on the padded chunk tail (repeats of the episode-final frame) instead of
    # masking it out of the rf/gripper losses. The tail then supervises "hold the final
    # pose" (delta≈0) and — with the end-signal gripper flip baked into the data — keeps
    # emitting the flipped trigger, so the policy learns to stop AND signal completion
    # (pi-style). Default False = legacy masking. Resume-pinned.
    loss_on_pad: bool = False
    # QK-norm (per-head RMSNorm on attention Q/K, learnable gain, fp32 compute) across the
    # task encoder and every DiT self/cross attention. Bounds attention logits by
    # construction — the fix for the long-run entropy-collapse divergence (train fine for
    # ~50k steps → slow rf drift → runaway; bf16 hits the cliff earlier). ARCHITECTURE
    # flag: not weight-compatible with qk_norm=False checkpoints; resume-pinned.
    qk_norm: bool = False

    # ---- Discrete gripper head --------------------------------------------------
    # Predict the gripper/trigger action dims with a separate obs-only BINARY head (sigmoid +
    # BCE) instead of the continuous rectified-flow action vector. Flow-matching spreads
    # probability mass across the 0↔1 gap of a bimodal gripper → mid-value vibration; a
    # classification head commits to a crisp 0/1 (see docs). When ``gripper_dims`` is NON-EMPTY
    # the flow operates ONLY on the complementary (arm) dims and these dims are filled by the
    # head. Empty ⇒ gripper stays in the flow (legacy). ``gripper_dims`` must be disjoint from
    # ``delta_action_dims``. The head reads the VT final tokens + state (H learned queries →
    # cross-attention → 2-layer MLP → H×len(gripper_dims) logits, thresholded at 0.5 at inference).
    gripper_dims: list[int] = field(default_factory=list)
    gripper_loss_weight: float = 0.2
    gripper_head_num_heads: int = 4
    gripper_head_mlp_ratio: float = 2.0
    # Causal-confusion (copycat) fix: keep the gripper's OWN current state out of the gripper
    # head's input. Otherwise the head shortcuts to "predict ≈ current gripper" (trivially low
    # BCE since the binary gripper barely changes) and never learns the VISUAL grasp cue → it
    # fails to open/close at the right time. Arm proprioception is kept.
    #   state_to_encoder=True : the head's cross-attention K/V excludes the GRIPPER state token
    #                           (image tokens + joint token only). NOTE: gripper state can still
    #                           leak into image tokens through the encoder's self-attention;
    #                           state_token_dropout mitigates. Watch gripper_loss vs val rollouts.
    #   state_to_encoder=False: legacy — the ``gripper_dims`` entries of the head's direct state
    #                           input are zeroed.
    # Default True (the fix). No effect when gripper_dims is empty.
    gripper_head_mask_gripper_state: bool = True

    # ---- Real-Time Chunking (RTC) -----------------------------------------------
    # Inference-time smooth real-time re-planning (confirmed effective in the HSG project).
    # NO retraining: guides the RF sampler
    # toward the previous chunk so chunk hand-offs are continuous. These are INFERENCE knobs
    # (ignored at training). The runtime supplies the previous chunk; the sampler builds
    # guidance weights from these.
    #   rtc_delay        : frozen prefix length d (steps consumed during the inference delay).
    #   rtc_soft_steps   : soft-transition length m after the frozen prefix.
    #   rtc_guidance_weight, rtc_decay : soft-region pull strength / ramp shape.
    #   rtc_stride       : re-plan every s executed steps (runner-side default).
    rtc_enabled: bool = False
    rtc_delay: int = 2
    rtc_soft_steps: int = 6
    rtc_guidance_weight: float = 1.0
    rtc_decay: str = "cosine"
    rtc_stride: int = 8

    # ---- Training-time RTC (TRTC, arXiv:2512.05964) -------------------------------
    # Simulate the inference delay AT TRAINING TIME: per sample, d ~ Unif{0..trtc_max_delay}
    # ground-truth actions are fed CLEAN as the chunk prefix with per-token flow timestep
    # t=1, and the RF loss is computed on the postfix only (prefix rows are inputs, not
    # targets — excluded even under loss_on_pad). At inference the sampler hard-clamps the
    # prefix each Euler step (dit.sample prefix_actions/prefix_len) — a drop-in replacement
    # for the soft-guided RTC with zero inference-time overhead. trtc is a TRAINING flag
    # recorded in the checkpoint (default False: old checkpoints never trained with prefix
    # conditioning must not be served with TRTC); trtc_inference is set by the serving
    # runtime, never at training. d=0 samples keep the plain no-prefix behavior. The
    # per-token timestep path reuses the same weights (AdaLN modulation applied per token),
    # so trtc fine-tunes FROM any existing checkpoint.
    trtc: bool = False
    trtc_max_delay: int = 8
    # Delay distribution over {0..max_delay}: 0 = uniform (legacy), q in (0,1) = P(d) ∝ q^d
    # (paper sim recipe). Dataclass default stays 0.0 so checkpoints trained before the
    # field existed keep deserializing as the uniform sampling they were trained with;
    # the hsg.train CLI defaults to 0.5 (see --trtc-delay-decay).
    trtc_delay_decay: float = 0.0
    trtc_inference: bool = False

    # ---- PCGrad for the heatmap aux loss (AFP, arXiv:2607.10655 App. A) -------------
    # The heatmap grounding gradient frequently CONFLICTS with the action (rf+gripper)
    # gradient. With pcgrad, when their dot product is negative the heatmap gradient is
    # projected onto the action gradient's orthogonal complement — the action update is
    # never modified (asymmetric: the aux loss is a directional constraint, not an equal
    # task). Training-behavior flag (hsg.train --pcgrad; recorded for provenance, no
    # architecture change, resumable onto any checkpoint). Single-process training only.
    pcgrad: bool = False


    # ---- Component freezing -----------------------------------------------------
    # Components whose weights are NOT updated during training (see hsg/components.py):
    # vision_encoder, state_encoder, task_encoder, action_expert, heatmap_head,
    # gripper_head. None ⇒ derive from the legacy `dinov3_freeze` (["vision_encoder"] by
    # default); __post_init__ always resolves it to a list. Training-behavior flag — no
    # effect on architecture or inference; may change between a checkpoint and a resume.
    frozen_components: list[str] | None = None

    # ---- Optimiser presets ------------------------------------------------------
    optimizer_lr: float = 1e-4
    optimizer_weight_decay: float = 1e-4
    optimizer_lr_backbone: float = 1e-5
    # Separate lr for the DiT action expert. None → falls back to optimizer_lr.
    optimizer_lr_dit: float | None = None

    def __post_init__(self):
        super().__post_init__()

        # Resolve frozen_components (canonical) and keep the legacy dinov3_freeze in sync.
        if self.frozen_components is None:
            self.frozen_components = [VISION_ENCODER] if self.dinov3_freeze else []
        self.frozen_components = parse_components(self.frozen_components)
        self.dinov3_freeze = VISION_ENCODER in self.frozen_components

        # DINOv3 needs raw [0, 1] images (it normalises internally). Force IDENTITY
        # unless the user explicitly picked something other than MEAN_STD.
        visual = self.normalization_mapping.get("VISUAL")
        if visual is None or visual == NormalizationMode.MEAN_STD:
            self.normalization_mapping["VISUAL"] = NormalizationMode.IDENTITY

        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. "
                f"Got {self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
        if self.n_obs_steps != 1:
            raise ValueError(
                f"Multiple observation steps not handled yet. Got `n_obs_steps={self.n_obs_steps}`"
            )
        if self.obs_kv_mode not in ("shared", "per_block_linear", "transformer"):
            raise ValueError(
                f"`obs_kv_mode` must be 'shared', 'per_block_linear', or 'transformer', "
                f"got {self.obs_kv_mode!r}."
            )
        if self.state_to_encoder and self.obs_kv_mode != "transformer":
            raise ValueError(
                "`state_to_encoder=True` (v2 task encoder) requires `obs_kv_mode='transformer'`; "
                f"got {self.obs_kv_mode!r}. For legacy modes pass state_to_encoder=False and "
                "dit_state_condition=True."
            )
        if not self.state_to_encoder and not self.dit_state_condition:
            raise ValueError(
                "state enters the model nowhere: `state_to_encoder=False` and "
                "`dit_state_condition=False`. Enable at least one."
            )
        if self.language_encoder_id and self.obs_kv_mode != "transformer":
            raise ValueError(
                "language conditioning (`language_encoder_id`) needs the task encoder: "
                f"`obs_kv_mode='transformer'`, got {self.obs_kv_mode!r}."
            )
        if self.language_max_length < 1:
            raise ValueError(f"`language_max_length` must be >= 1, got {self.language_max_length}.")
        if self.language_token_layer < 0:
            raise ValueError(f"`language_token_layer` must be >= 0, got {self.language_token_layer}.")
        if self.language_token_layer and not self.language_encoder_id:
            raise ValueError("`language_token_layer` needs `language_encoder_id`.")
        if self.time_warp_gamma and not (self.time_warp_gamma >= 1.0):
            raise ValueError(f"`time_warp_gamma` must be 0 (off) or >= 1, got {self.time_warp_gamma}.")
        if self.time_warp_slope < 0.0:
            raise ValueError(f"`time_warp_slope` must be >= 0, got {self.time_warp_slope}.")
        if self.time_warp_slope > 0.0 and self.time_warp_gamma > 1.0:
            raise ValueError(
                "`time_warp_gamma` and `time_warp_slope` are mutually exclusive — pick the "
                "progress ramp (gamma) or the remaining ramp (slope)."
            )
        if self.time_warp_max_speed and self.time_warp_slope <= 0.0:
            raise ValueError("`time_warp_max_speed` is only meaningful with `time_warp_slope` > 0.")
        if self.time_warp_hold < 0.0:
            raise ValueError(f"`time_warp_hold` must be >= 0, got {self.time_warp_hold}.")
        if self.time_warp_hold and self.time_warp_slope <= 0.0:
            raise ValueError("`time_warp_hold` is only meaningful with `time_warp_slope` > 0.")
        if not (0.0 <= self.state_token_dropout < 1.0):
            raise ValueError(
                f"`state_token_dropout` must be in [0, 1), got {self.state_token_dropout}."
            )
        if self.delta_action and not self.delta_action_dims:
            raise ValueError("`delta_action=True` requires a non-empty `delta_action_dims`.")
        if self.delta_rotation_dims:
            unknown_rot = set(self.delta_rotation_dims) - set(self.delta_action_dims)
            if unknown_rot:
                raise ValueError(
                    f"`delta_rotation_dims` must be a subset of `delta_action_dims`; "
                    f"extra={sorted(unknown_rot)}."
                )
            if len(self.delta_rotation_dims) % 3:
                raise ValueError(
                    f"`delta_rotation_dims` must form [rx,ry,rz] triplets, "
                    f"got {sorted(self.delta_rotation_dims)}."
                )
        if self.gripper_dims:
            overlap = set(self.gripper_dims) & set(self.delta_action_dims)
            if overlap:
                raise ValueError(
                    f"`gripper_dims` must be disjoint from `delta_action_dims`; overlap={sorted(overlap)}."
                )
        if self.heatmap_camera_keys:
            unknown = [k for k in self.heatmap_camera_keys if k not in self.input_features]
            if unknown:
                raise ValueError(
                    f"`heatmap_camera_keys` contains keys not present in `input_features`: {unknown}"
                )
            # Consolidation scope: heatmap aux is wired only for the visual transformer.
            if self.obs_kv_mode != "transformer":
                raise ValueError(
                    "heatmap aux (`heatmap_camera_keys`) is only supported with "
                    f"`obs_kv_mode='transformer'`, got {self.obs_kv_mode!r}."
                )
        if self.heatmap_aux_head_type not in ("conv", "token_mlp"):
            raise ValueError(
                f"`heatmap_aux_head_type` must be 'conv' or 'token_mlp', got "
                f"{self.heatmap_aux_head_type!r}."
            )
        if self.norm_type != "group":
            raise ValueError(
                f"`norm_type` must be 'group' (BatchNorm was removed from HSG-v2), "
                f"got {self.norm_type!r}."
            )

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            weight_decay=self.optimizer_weight_decay,
        )

    def get_scheduler_preset(self) -> None:
        return None

    def validate_features(self) -> None:
        if not self.image_features:
            raise ValueError("You must provide at least one image feature among the inputs.")

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
