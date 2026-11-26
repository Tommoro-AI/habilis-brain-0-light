#!/usr/bin/env python
"""Warp-aware RTC alignment proof.

CLAIM: RTC/TRTC chunk alignment is EXACT for time-warped models — no warp-aware
machinery is needed beyond what serving already does.

WHY: both warp profiles in ``hsg.data.warp_positions`` step an autonomous flow
    f_{k+1} = f_k + speed(f_k)
whose speed depends only on the ABSOLUTE source position (remaining ramp: frames left
to the episode end; legacy progress ramp: normalized position). An autonomous flow
satisfies the semigroup property F^{s+j}(a) = F^j(F^s(a)): the previous chunk's row
s+j and row j of a new chunk anchored at the previous chunk's row-s position land on
THE SAME source position. Consecutive chunks therefore share one timeline, and the
serving-side alignment (shift by s + per-horizon h[k+s] -> h[k] retarget on SO(3))
is exact for warped data — the very conditioning TRTC trains on (the chunk's own
first d rows) is what serving reconstructs from the previous chunk.

This file turns that argument into regression tests:

  1. --orbit  (numpy only): semigroup equality of warp_positions for the remaining
     ramp (slope/cap/hold, fractional anchors, episode-end clamp) and the legacy
     progress ramp.
  2. --serving (torch + hsg.rotation): synthetic EEF
     episode -> warped per-horizon-normalized delta chunks exactly like training;
     the serving retarget (hsg.rtc.retarget_prev_deltas_perhorizon) applied
     to the PREVIOUS chunk must reproduce the CURRENT chunk's first d rows.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))


def run_orbit() -> None:
    from hsg.data import warp_positions

    rng = np.random.default_rng(0)
    T, chunk, s = 240, 30, 8
    cases = [
        dict(gamma=1.0, slope=0.01, max_speed=3.0, hold=60.0),   # capped ramp, long hold
        dict(gamma=1.0, slope=0.01, max_speed=2.0, hold=30.0),   # capped ramp, short hold
        dict(gamma=1.0, slope=0.02, max_speed=0.0, hold=0.0),    # uncapped, no hold
        dict(gamma=2.0, slope=0.0, max_speed=0.0, hold=0.0),     # legacy progress ramp
    ]
    anchors = np.concatenate([
        rng.uniform(0, T - 1, size=8),            # fractional anchors (serving reality)
        np.array([0.0, float(T - chunk), float(T - 5), float(T - 2)]),  # end-clamp region
    ])
    for case in cases:
        prev_pos, prev_pad = warp_positions(T, anchors, chunk, **case)
        # New chunk anchored exactly at the previous chunk's row-s position.
        cur_pos, cur_pad = warp_positions(T, prev_pos[:, s], chunk, **case)
        n_overlap = chunk - s
        if not np.array_equal(prev_pos[:, s:], cur_pos[:, :n_overlap]):
            diff = np.abs(prev_pos[:, s:] - cur_pos[:, :n_overlap]).max()
            raise SystemExit(f"[orbit] FAIL {case}: positions diverge (max {diff:.3e})")
        # Pad flags: identical except row 0 of the new chunk, which is by definition a
        # real frame (the anchor) even when the previous chunk had already clamped.
        if not np.array_equal(prev_pad[:, s + 1:], cur_pad[:, 1:n_overlap]):
            raise SystemExit(f"[orbit] FAIL {case}: pad flags diverge beyond row 0")
        print(f"[orbit] OK {case} — rows [s,chunk) == rows [0,chunk-s), bit-exact")
    print("[orbit] PASS — warp flow is autonomous: consecutive chunks share one timeline")


def run_serving() -> None:
    import torch

    from hsg.rtc import retarget_prev_deltas_perhorizon
    from hsg.data import ROTATION_DELTA_FRAME, rotation_delta_fns, sample_action_at_positions, warp_positions

    delta_fn, _ = rotation_delta_fns()
    rng = np.random.default_rng(1)
    T, chunk, s, d = 240, 30, 8, 6
    slope, cap, hold = 0.01, 3.0, 60.0

    # Synthetic absolute EEF trajectory: smooth positions + slowly rotating axis-angle +
    # a binary trigger (layout [x, y, z, rx, ry, rz, trigger], as the right-arm models).
    t = np.linspace(0, 1, T)
    pos_xyz = np.stack([
        0.4 + 0.1 * np.sin(2 * np.pi * t),
        -0.1 + 0.15 * np.cos(2 * np.pi * t * 0.7),
        0.3 + 0.05 * np.sin(2 * np.pi * t * 1.3 + 1.0),
    ], axis=1)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = 0.8 * np.sin(2 * np.pi * t * 0.5)  # smooth rotation about a fixed axis
    base_aa = rng.normal(size=3) * 0.3
    aa = base_aa[None, :] + axis[None, :] * angle[:, None]
    trig = (t > 0.7).astype(np.float64)[:, None]
    A = torch.tensor(np.concatenate([pos_xyz, aa, trig], axis=1), dtype=torch.float32)

    rot_starts = [3]
    hold_dims = [6]
    dims = list(range(6))            # delta dims within the 7-dim layout (trigger absolute)
    rot_starts_within = [3]          # rotation triplet start within `dims`
    h = torch.tensor(rng.uniform(0.5, 2.0, size=(chunk, 6)), dtype=torch.float32)

    def normalized_chunk(anchor: float) -> tuple[torch.Tensor, np.ndarray]:
        """Training-style chunk: warped rows -> delta vs the anchor state -> / h."""
        pos, _ = warp_positions(T, [anchor], chunk, gamma=1.0, slope=slope,
                                max_speed=cap, hold=hold)
        rows = sample_action_at_positions(A, pos[0], rot_starts, hold_dims=hold_dims)
        state = sample_action_at_positions(A, np.array([anchor]), rot_starts,
                                           hold_dims=hold_dims)[0]
        delta = rows[:, :6].clone()
        delta[:, :3] -= state[:3]
        delta[:, 3:6] = delta_fn(
            state[3:6].expand(chunk, 3).contiguous(), rows[:, 3:6].contiguous(),
            frame=ROTATION_DELTA_FRAME,
        )
        return delta / h, state.numpy().astype(np.float32)

    worst = 0.0
    for a_prev in [3.0, 40.0, 95.5, 150.2, float(T - chunk - 1)]:
        prev_pos, _ = warp_positions(T, [a_prev], chunk, gamma=1.0, slope=slope,
                                     max_speed=cap, hold=hold)
        a_cur = float(prev_pos[0, s])  # serving: the robot stands here at the next obs
        prev_norm, state_prev = normalized_chunk(a_prev)
        cur_norm, state_now = normalized_chunk(a_cur)

        # Serving alignment: shift prev rows (and their scales) by s, then retarget the
        # deltas from state_prev to state_now with per-row re-normalization h[k+s]->h[k].
        n = chunk - s
        prev_aligned = torch.cat([prev_norm[s:], prev_norm[-1:].expand(s, -1)], dim=0)
        h_shift = torch.cat([h[s:], h[-1:].expand(s, -1)], dim=0)
        re = retarget_prev_deltas_perhorizon(
            prev_aligned, h, h_shift, state_prev, state_now, dims, rot_starts_within
        )
        err = (re[:d] - cur_norm[:d]).abs().max().item()
        worst = max(worst, err)
        status = "OK" if err < 1e-4 else "FAIL"
        print(f"[serving] {status} a_prev={a_prev:7.1f} -> a_cur={a_cur:7.2f}  "
              f"max|prefix diff| over d={d} rows: {err:.2e}")
        if err >= 1e-4:
            raise SystemExit("[serving] FAIL: retargeted prev prefix != current chunk rows")
        # The overlap beyond the prefix must agree as well (same timeline up to chunk-s).
        err_full = (re[:n] - cur_norm[:n]).abs().max().item()
        if err_full >= 1e-4:
            raise SystemExit(f"[serving] FAIL: overlap rows diverge ({err_full:.2e})")
    print(f"[serving] PASS — serving retarget reproduces the warped chunk's own prefix "
          f"(worst {worst:.2e}; fp32 SO(3) round-trip noise only)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--orbit", action="store_true")
    ap.add_argument("--serving", action="store_true")
    args = ap.parse_args()
    if not (args.orbit or args.serving):
        args.orbit = args.serving = True
    if args.orbit:
        run_orbit()
    if args.serving:
        run_serving()


if __name__ == "__main__":
    main()
