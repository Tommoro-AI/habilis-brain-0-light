"""Real-Time Chunking helpers shared by serving code and tests."""

from __future__ import annotations

import numpy as np
import torch


def retarget_prev_deltas_perhorizon(
    prev_norm_rows: torch.Tensor,
    h: torch.Tensor,
    h_shift: torch.Tensor,
    state_prev: np.ndarray,
    state_now: np.ndarray,
    dims: list[int],
    rot_starts_within: list[int],
) -> torch.Tensor:
    """RTC delta base-shift (per-horizon norm): retarget the cached plan's deltas from
    ``state_prev`` to ``state_now`` so the guidance enforces ABSOLUTE continuity.

    ``prev_norm_rows`` (chunk, D_delta) is the previous plan's NORMALIZED deltas already
    aligned to this chunk's rows (shifted by s); ``h_shift`` carries the matching aligned
    scales h[k+s], ``h`` the current rows' scales — the retarget happens in REAL delta
    space and is re-normalized per current row.

    JOINT path (``rot_starts_within`` empty — every delta dim Euclidean):
        D̂_new[k] = (D̂_prev[k+s]·h[k+s] − Δstate) / h[k]
    EEF path (axis-angle triplets): position dims as above; each rotation triplet is
    retargeted ON SO(3) — the absolute target orientation is reconstructed from the prev
    state and re-expressed relative to the new state (hsg.rotation, same frame as training):
        R_tgt[k] = apply_delta_axis_angle(aa_prev, D_prev[k])
        D_new[k] = delta_axis_angle(aa_now, R_tgt[k]) / h[k]
    Subtraction there would not be a relative rotation (see hsg.rotation).
    """
    device, dtype = prev_norm_rows.device, prev_norm_rows.dtype
    real = prev_norm_rows * h_shift  # (chunk, D) real deltas of the aligned prev rows
    dstate = torch.as_tensor(
        (state_now[dims] - state_prev[dims]).astype(np.float32), device=device, dtype=dtype
    )
    if not rot_starts_within:
        return (real - dstate) / h

    from .data import ROTATION_DELTA_FRAME, rotation_delta_fns  # lazy: EEF models only

    delta_fn, apply_fn = rotation_delta_fns()
    rot_pos = {q for p in rot_starts_within for q in range(p, p + 3)}
    pos_cols = [j for j in range(len(dims)) if j not in rot_pos]
    real[:, pos_cols] = real[:, pos_cols] - dstate[pos_cols]
    n_rows = real.shape[0]
    for p in rot_starts_within:
        trip = [dims[p + j] for j in range(3)]  # full-action indices of [rx, ry, rz]
        aa_prev = torch.as_tensor(state_prev[trip], dtype=torch.float32, device=device)
        aa_now = torch.as_tensor(state_now[trip], dtype=torch.float32, device=device)
        tgt = apply_fn(
            aa_prev.expand(n_rows, 3).contiguous(),
            real[:, p : p + 3].to(torch.float32),
            frame=ROTATION_DELTA_FRAME,
        )
        real[:, p : p + 3] = delta_fn(
            aa_now.expand(n_rows, 3).contiguous(), tgt, frame=ROTATION_DELTA_FRAME
        ).to(dtype)
    return real / h
