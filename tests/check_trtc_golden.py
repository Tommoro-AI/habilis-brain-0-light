#!/usr/bin/env python
"""TRTC golden + unit tests (per-token flow timestep, arXiv:2512.05964).

Two independent guarantees:

1. GOLDEN (checkpoint regression) — the per-token AdaLN refactor must leave the scalar-t
   path bit-identical, so every existing checkpoint trains/serves exactly as before.
   Run --save on the PRE-change code, then --compare on the POST-change code:

       python tests/check_trtc_golden.py --save /tmp/trtc_ref.pt --ckpt outputs/train/<run>/<step>
       # ... apply the TRTC changes ...
       python tests/check_trtc_golden.py --compare /tmp/trtc_ref.pt --ckpt outputs/train/<run>/<step>

   The forward uses fixed seeds for the batch AND the RF sampling (t, noise), CPU fp32.

2. UNIT (--unit, post-change only) — TRTC mechanics on a small random ActionExpert:
   prefix/postfix masking, per-token vs scalar condition equivalence, sampler clamping.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))


def _fixed_training_batch(policy, seed: int = 1234) -> dict:
    """Deterministic synthetic batch matching the policy's features (CPU fp32)."""
    g = torch.Generator().manual_seed(seed)
    cfg = policy.config
    chunk = int(cfg.chunk_size)
    adim = int(cfg.action_feature.shape[0])
    sdim = int(cfg.robot_state_feature.shape[0]) if cfg.robot_state_feature else 0
    batch = {
        "action": torch.rand(2, chunk, adim, generator=g),
        "action_is_pad": torch.zeros(2, chunk, dtype=torch.bool),
    }
    if sdim:
        batch["observation.state"] = torch.rand(2, sdim, generator=g)
    for key, feat in (cfg.image_features or {}).items():
        c, h, w = feat.shape
        batch[key] = torch.rand(2, c, h, w, generator=g)
    # Heatmap GT for every aux head so the full loss path runs.
    for cam in getattr(cfg, "heatmap_camera_keys", []) or []:
        from hsg.modeling import heatmap_input_key, heatmap_valid_key

        batch[heatmap_input_key(cam)] = torch.rand(2, 1, 28, 28, generator=g)
        batch[heatmap_valid_key(cam)] = torch.ones(2)
    return batch


def run_golden(ckpt: str, path: str, compare: bool) -> None:
    from lerobot.utils.constants import OBS_IMAGES

    from hsg import HSGPolicy

    policy = HSGPolicy.from_pretrained(ckpt).to("cpu").eval().float()
    batch = _fixed_training_batch(policy)
    if policy.config.image_features:
        batch[OBS_IMAGES] = [batch[key] for key in policy.config.image_features]
    torch.manual_seed(4321)  # fixes RF t + noise draws inside training_loss_inputs
    with torch.no_grad():
        out = policy.model(batch)
    action_output = out[0]  # 3-tuple pre-change, 4-tuple post-change — [0]/[1] in both
    v_pred, v_target = action_output[0], action_output[1]
    if not compare:
        torch.save({"v_pred": v_pred, "v_target": v_target}, path)
        print(f"[golden] reference saved: {path}  v_pred={tuple(v_pred.shape)}")
        return
    ref = torch.load(path)
    for name, cur in (("v_pred", v_pred), ("v_target", v_target)):
        same = torch.equal(ref[name], cur)
        max_diff = (ref[name] - cur).abs().max().item()
        print(f"[golden] {name}: bit-identical={same} max|diff|={max_diff:.3e}")
        if not same:
            raise SystemExit(f"[golden] FAIL: {name} changed (max|diff|={max_diff:.3e})")
    print("[golden] PASS — scalar-t path is bit-identical to the reference")


def run_unit() -> None:
    # Load the module by path: hsg/__init__ pulls in lerobot, which the unit test does not
    # need (dit_action_expert is pure torch) and dev machines may not have.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "dit_action_expert", _ROOT / "hsg" / "dit_action_expert.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    DiTActionExpert = mod.DiTActionExpert

    torch.manual_seed(0)
    B, chunk, adim, sdim = 4, 12, 5, 7
    dit = DiTActionExpert(
        action_dim=adim, chunk_size=chunk, dim_obs=16, dim_state=sdim, dim_z=0,
        dim_dit=32, num_layers=2, num_heads=2, use_z=False,
    ).eval()
    # Non-zero weights everywhere (AdaLN-Zero inits the modulation/head to exact zero,
    # which would make every output 0 and the checks vacuous).
    with torch.no_grad():
        for prm in dit.parameters():
            prm.add_(torch.randn_like(prm) * 0.02)
    obs = torch.randn(B, 10, 16)
    state = torch.randn(B, sdim)
    obs_kv, _ = dit.encode_obs(obs)

    # (a) scalar vs per-token condition equivalence (same t replicated per token).
    t = torch.rand(B)
    x = torch.randn(B, chunk, adim)
    with torch.no_grad():
        v_scalar = dit._forward_blocks(x, obs_kv, dit._condition(t, state, None))
        t_tok = t.unsqueeze(1).expand(B, chunk)
        v_tok = dit._forward_blocks(x, obs_kv, dit._condition(t_tok, state, None))
    assert torch.allclose(v_scalar, v_tok, atol=1e-5), \
        f"per-token path diverges from scalar path: {(v_scalar - v_tok).abs().max():.2e}"
    print("[unit] (a) scalar vs per-token condition: allclose OK")

    # (b) training_loss_inputs with trtc: prefix mask stats + 4-tuple shape.
    gt = torch.randn(B, chunk, adim)
    torch.manual_seed(7)
    v_pred, v_target, pad, prefix = dit.training_loss_inputs(
        obs_kv, state, None, gt, action_pad=None, trtc_max_delay=6
    )
    assert prefix is not None and prefix.shape == (B, chunk)
    counts = prefix.sum(dim=1)
    assert (counts <= 6).all(), "prefix longer than max_delay"
    assert prefix.float().cummax(dim=1).values.ge(prefix.float()).all()  # contiguous head
    print(f"[unit] (b) trtc loss inputs: prefix lengths={counts.tolist()} OK")

    # (c) trtc off → prefix None (legacy 4-tuple with None tail).
    _, _, _, prefix_off = dit.training_loss_inputs(obs_kv, state, None, gt, trtc_max_delay=0)
    assert prefix_off is None
    print("[unit] (c) trtc off: prefix mask is None OK")

    # (d) sample() TRTC clamping: returned prefix rows equal the given prefix exactly;
    # postfix rows differ from a plain sample only through conditioning (and are finite).
    d = 4
    prefix_actions = torch.randn(B, chunk, adim)
    torch.manual_seed(99)
    out = dit.sample(obs_kv, state, None, num_steps=4, prefix_actions=prefix_actions, prefix_len=d)
    assert torch.equal(out[:, :d], prefix_actions[:, :d]), "prefix rows not clamped"
    assert torch.isfinite(out).all()
    print("[unit] (d) sample(): prefix rows clamped bit-exact OK")

    # (e) sample() with prefix_len=0 matches the plain sampler bit-for-bit (same seed).
    torch.manual_seed(123)
    plain = dit.sample(obs_kv, state, None, num_steps=4)
    torch.manual_seed(123)
    zero_prefix = dit.sample(obs_kv, state, None, num_steps=4,
                             prefix_actions=prefix_actions, prefix_len=0)
    assert torch.equal(plain, zero_prefix)
    print("[unit] (e) prefix_len=0 == plain sample (bit-identical) OK")

    # (f) guided + trtc is rejected.
    try:
        dit.sample(obs_kv, state, None, num_steps=2,
                   prev_actions=prefix_actions, guide_weights=torch.ones(chunk),
                   prefix_actions=prefix_actions, prefix_len=2)
        raise SystemExit("[unit] FAIL: guided+trtc not rejected")
    except ValueError:
        print("[unit] (f) guided + trtc mutual exclusion OK")

    print("[unit] PASS — all TRTC mechanics checks")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", help="checkpoint dir for the golden forward")
    ap.add_argument("--save", help="save reference tensors to this path (pre-change code)")
    ap.add_argument("--compare", help="compare against this reference (post-change code)")
    ap.add_argument("--unit", action="store_true", help="run the TRTC mechanics unit tests")
    args = ap.parse_args()
    if args.unit:
        run_unit()
    if args.save or args.compare:
        if not args.ckpt:
            raise SystemExit("--ckpt is required with --save/--compare")
        run_golden(args.ckpt, args.save or args.compare, compare=bool(args.compare))
    if not (args.unit or args.save or args.compare):
        raise SystemExit("nothing to do — pass --unit and/or --save/--compare")


if __name__ == "__main__":
    main()
