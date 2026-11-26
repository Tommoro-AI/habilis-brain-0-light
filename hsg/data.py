"""Data pipeline for HSG.

Loads a local lerobot v3.0 dataset and optionally subsets it by wall-clock
duration. Wrappers add delta actions, heatmap ground truth and language commands on top
of the RGB images, robot state and action chunks.

Typical usage:

    from hsg.data import make_dataset
    dataset, info = make_dataset(
        root="dataset/my_dataset",
        chunk_size=100,
        max_duration_seconds=30 * 60,   # ~30 min of recordings
    )
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def _load_dataset_info(root: Path) -> dict:
    with open(root / "meta" / "info.json") as f:
        return json.load(f)


def _load_episodes_meta(root: Path) -> pd.DataFrame:
    files = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No episode metadata found under {root}/meta/episodes/")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def pick_episodes_for_duration(
    episodes_df: pd.DataFrame,
    fps: int,
    max_seconds: float,
    selection: Literal["prefix", "random"] = "prefix",
    seed: int = 0,
) -> list[int]:
    """Pick episodes whose total length stays at or just under `max_seconds`.

    - "prefix": take episodes in ascending episode_index order.
    - "random": shuffle with `seed` then accumulate until the budget is exhausted.
    """
    max_frames = int(round(max_seconds * fps))
    df = episodes_df[["episode_index", "length"]].copy()

    if selection == "prefix":
        df = df.sort_values("episode_index")
    elif selection == "random":
        df = df.sample(frac=1.0, random_state=seed)
    else:
        raise ValueError(f"Unknown selection mode: {selection}")

    keep: list[int] = []
    total = 0
    for ep_idx, length in zip(df["episode_index"], df["length"], strict=True):
        ep_idx, length = int(ep_idx), int(length)
        if total + length > max_frames and keep:
            break
        keep.append(ep_idx)
        total += length
        if total >= max_frames:
            break
    return sorted(keep)


def make_act_delta_timestamps(fps: int, chunk_size: int) -> dict[str, list[float]]:
    """Predict `chunk_size` actions starting at t=0 (current frame)."""
    return {"action": [i / fps for i in range(chunk_size)]}


def _load_episode_action_state(root: Path, episodes: list[int] | None):
    """Yield ``(episode_index, action[T,A], state[T,S])`` float64 arrays per episode."""
    files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No data parquet under {root}/data/")
    ep_set = {int(e) for e in episodes} if episodes is not None else None
    for f in files:
        df = pd.read_parquet(
            f, columns=["episode_index", "frame_index", "action", "observation.state"]
        )
        if ep_set is not None:
            df = df[df["episode_index"].isin(ep_set)]
        if not len(df):
            continue
        for ep, g in df.groupby("episode_index"):
            g = g.sort_values("frame_index")
            A = np.stack(g["action"].to_numpy()).astype(np.float64)
            S = np.stack(g["observation.state"].to_numpy()).astype(np.float64)
            yield int(ep), A, S


# ---------------------------------------------------------------------------
# EEF rotation-aware delta (axis-angle dims) — backed by hsg.rotation
# ---------------------------------------------------------------------------

# SO(3) delta frame used EVERYWHERE (training targets here, restoration at inference
# time, RTC retarget in hsg/rtc.py). "ee" = body-frame delta log(R_prevᵀ·R_next) — FIXED
# by the hsg.rotation convention: ee-frame deltas are invariant to the R0 re-centering of
# the EEF orientation representation (R0 cancels in R_prevᵀ·R_next), so delta targets
# are identical on centered and uncentered data. Do NOT switch back to "base"
# (spatial): its R0 conjugation makes deltas depend on the centering.
ROTATION_DELTA_FRAME = "ee"


def rotation_delta_fns():
    """(delta_axis_angle, apply_delta_axis_angle) from ``hsg.rotation`` (lazy import)."""
    from .rotation import apply_delta_axis_angle, delta_axis_angle

    return delta_axis_angle, apply_delta_axis_angle


def rotation_triplet_starts(delta_dims: list[int], rotation_dims: list[int]) -> list[int]:
    """Validate axis-angle rotation dims and return each [rx,ry,rz] triplet's START
    POSITION *within delta_dims* (the aa delta is a 3-vector — dims must come as
    consecutive action indices AND sit contiguously inside delta_dims)."""
    rot = sorted({int(i) for i in (rotation_dims or [])})
    if not rot:
        return []
    dims = [int(i) for i in delta_dims]
    pos = {d: j for j, d in enumerate(dims)}
    missing = [d for d in rot if d not in pos]
    if missing:
        raise ValueError(f"delta_rotation_dims {missing} not in delta_action_dims {dims}")
    if len(rot) % 3:
        raise ValueError(f"delta_rotation_dims must form [rx,ry,rz] triplets, got {rot}")
    starts: list[int] = []
    for i in range(0, len(rot), 3):
        a, b, c = rot[i : i + 3]
        if (b, c) != (a + 1, a + 2) or (pos[b], pos[c]) != (pos[a] + 1, pos[a] + 2):
            raise ValueError(
                f"rotation triplet {rot[i:i + 3]} must be consecutive action dims and "
                "contiguous within delta_action_dims"
            )
        starts.append(pos[a])
    return starts


def rotation_aware_delta(
    action_sel: torch.Tensor, state_sel: torch.Tensor, triplet_starts: list[int]
) -> torch.Tensor:
    """``action − state`` per dim, except each aa triplet uses SO(3) composition
    (``hsg.rotation.delta_axis_angle``). Inputs are already sliced to the delta dims;
    ``state_sel`` must broadcast against ``action_sel`` (..., D_delta)."""
    delta = action_sel - state_sel
    if triplet_starts:
        delta_fn, _ = rotation_delta_fns()
        state_b = torch.broadcast_to(state_sel, action_sel.shape)
        for p in triplet_starts:
            a = state_b[..., p : p + 3].reshape(-1, 3)
            b = action_sel[..., p : p + 3].reshape(-1, 3)
            delta[..., p : p + 3] = delta_fn(a, b, frame=ROTATION_DELTA_FRAME).reshape(
                action_sel[..., p : p + 3].shape
            )
    return delta


# ---------------------------------------------------------------------------
# Time-warped chunk sampling (phase-dependent speed) — SHARED functions.
# The training wrapper (TimeWarpChunkWrapper) and the offline per-horizon stats MUST
# produce bit-identical targets, so both call exactly these two functions — never
# re-derive the warp math elsewhere.
#
# TODO(time-warp): ramp keyed on REMAINING DISTANCE TO GOAL
#   (EEF-to-target pose distance) instead of remaining time — removes the demo-pace
#   proxy noise (same physical distance ⇒ same speed even if the demonstrator paused).
# ---------------------------------------------------------------------------


def warp_positions(
    T: int, anchors, chunk_size: int, gamma: float, slope: float = 0.0, max_speed: float = 0.0,
    hold: float = 0.0,
):
    """Raw-frame positions of a warped chunk for each anchor: (N, chunk) float, plus a
    (N, chunk) bool pad mask (True = the position clamped at the episode tail).

    Two speed profiles over the ORIGINAL frame position u ∈ [0, T-1] (mutually exclusive;
    ``slope > 0`` selects the remaining ramp and ``gamma`` is then ignored):

      progress ramp (legacy):    speed(u) = γ − (γ−1)·u/(T−1)
      remaining ramp:            speed(u) = min(1 + slope·max(T−1−u−hold, 0), max_speed)
                                 # max_speed ≤ 1 ⇒ uncapped

    f_0 = anchor; f_{k+1} = f_k + speed(f_k) — both profiles reach exactly 1x at the
    episode end, so executing the sampled rows at the native control rate plays the
    approach fast and the final alignment at the demo speed. The remaining ramp keys the
    speed on FRAMES LEFT TO THE EPISODE END (not normalized progress): episodes recorded
    from heterogeneous start positions give the same task phase the same speed, instead
    of the contradictory targets the progress ramp assigns (a demo captured just before
    the finish would otherwise start at full γ). ``hold`` (raw frames, remaining-ramp
    only) pins the LAST ``hold`` frames at exactly 1x — a guaranteed unwarped precision
    tail (frames ≡ executed steps there), decoupling "how fast the approach is" (slope,
    cap) from "how much untouched finish" (hold); the profile stays continuous (speed=1
    at the hold boundary). γ=1 / slope=0 degenerates to the plain uniform chunk
    (positions = anchor+k), which anchors the regression tests.
    """
    p = np.asarray(anchors, dtype=np.float64).reshape(-1).copy()
    n = p.shape[0]
    pos = np.empty((n, int(chunk_size)), dtype=np.float64)
    pad = np.zeros((n, int(chunk_size)), dtype=bool)
    end = float(max(T - 1, 0))
    denom = float(max(T - 1, 1))
    use_slope = float(slope) > 0.0
    # Pad semantics == lerobot's (`abs_idx + delta >= ep_end`): the FIRST row that lands
    # on the final frame is a real sample; only the clamped REPEATS after it are padding.
    # (Marking the final-frame row itself as pad would mask episode-final supervision
    # such as the end-signal gripper flip.)
    at_end_prev = np.zeros(n, dtype=bool)
    for k in range(int(chunk_size)):
        pos[:, k] = p
        pad[:, k] = at_end_prev
        at_end_prev = p >= end - 1e-9
        if use_slope:
            step = 1.0 + float(slope) * np.maximum(end - p - float(hold), 0.0)
            if float(max_speed) > 1.0:
                step = np.minimum(step, float(max_speed))
        else:
            step = gamma - (gamma - 1.0) * (p / denom)
        p = np.minimum(p + step, end)
    # row 0 is the anchor itself — never padded (it is always a real frame).
    return pos, pad


def sample_action_at_positions(
    A: torch.Tensor,
    positions: np.ndarray,
    rotation_triplet_starts: list[int],
    hold_dims: list[int] | None = None,
) -> torch.Tensor:
    """Sample action rows at fractional raw-frame ``positions`` from ``A`` (T, D).

    Position-like dims: linear interpolation. Axis-angle triplets (starts are column
    indices into A's layout): exact first-order slerp via hsg.rotation —
    ``apply(aa_lo, α·delta(aa_lo, aa_hi, ee), ee)`` (same ee-frame convention as the
    delta targets). ``hold_dims`` (binary triggers): zero-order hold (value at floor),
    never averaged — a 0.33 trigger would be out-of-distribution.
    """
    pos = torch.as_tensor(positions, dtype=torch.float64, device=A.device).reshape(-1)
    T = A.shape[0]
    lo = pos.floor().long().clamp_(0, T - 1)
    hi = (lo + 1).clamp_(max=T - 1)
    alpha = (pos - lo.to(pos.dtype)).to(A.dtype).unsqueeze(-1)  # (N, 1)
    A_lo, A_hi = A[lo], A[hi]
    out = (1.0 - alpha) * A_lo + alpha * A_hi
    for d in hold_dims or []:
        out[:, d] = A_lo[:, d]
    if rotation_triplet_starts:
        delta_fn, apply_fn = rotation_delta_fns()
        for p0 in rotation_triplet_starts:
            aa_lo = A_lo[:, p0 : p0 + 3]
            d_full = delta_fn(aa_lo, A_hi[:, p0 : p0 + 3], frame=ROTATION_DELTA_FRAME)
            out[:, p0 : p0 + 3] = apply_fn(aa_lo, alpha * d_full, frame=ROTATION_DELTA_FRAME)
    return out


class TimeWarpChunkWrapper(Dataset):
    """Rebuild each sample's action chunk on the warped timeline (see warp_positions).

    Wraps AFTER the feature subset (operates in the model's sliced layout) and BEFORE
    DeltaActionWrapper (which consumes the warped absolute targets unchanged). The base
    dataset must be built with a LONGER uniform action window (≥ ceil((chunk−1)·γ)+2 rows)
    so every fractional position falls inside it; the wrapper reduces it back to
    ``chunk_size`` rows and rewrites ``action_is_pad`` to "position clamped at the tail"
    (identical to the uniform pad semantics at γ=1). The observation (vision/state) stays
    the untouched anchor frame.
    """

    def __init__(self, base, chunk_size: int, gamma: float, episode_lengths: dict[int, int],
                 rotation_triplet_starts: list[int], hold_dims: list[int] | None = None,
                 slope: float = 0.0, max_speed: float = 0.0, hold: float = 0.0):
        self.base = base
        self.chunk_size = int(chunk_size)
        self.gamma = float(gamma)
        self.slope = float(slope)
        self.max_speed = float(max_speed)
        self.hold = float(hold)
        self.lengths = {int(k): int(v) for k, v in episode_lengths.items()}
        self.rot_starts = list(rotation_triplet_starts)
        self.hold_dims = list(hold_dims or [])

    def __len__(self) -> int:
        return len(self.base)

    def __getattr__(self, name: str):
        return getattr(self.base, name)

    def __getitem__(self, idx: int) -> dict:
        sample = self.base[idx]
        A = sample["action"]  # (W, D) uniform window rows [t0 .. t0+W-1]
        t0 = _as_int(sample["frame_index"])
        T = self.lengths[_as_int(sample["episode_index"])]
        pos_abs, pad = warp_positions(
            T, [t0], self.chunk_size, self.gamma, slope=self.slope, max_speed=self.max_speed,
            hold=self.hold,
        )
        pos_rel = np.clip(pos_abs[0] - t0, 0.0, A.shape[0] - 1)  # window-local positions
        sample["action"] = sample_action_at_positions(A, pos_rel, self.rot_starts, self.hold_dims)
        sample["action_is_pad"] = torch.as_tensor(pad[0], dtype=torch.bool)
        return sample


def compute_delta_action_stats(
    root: Path, episodes: list[int] | None, chunk_size: int, delta_dims: list[int]
) -> dict[str, np.ndarray]:
    """Offline mean/std/min/max of the model-visible action at the delta dims.

    ``delta[t0, k] = action[t0 + k, i] - state[t0, i]`` over every anchor ``t0`` and chunk
    offset ``k ∈ [0, chunk_size)`` (tail padded by repeating the last frame). Deterministic
    over a fixed dataset → precomputed ONCE so normalization uses fixed constants. Depends
    on ``chunk_size`` (deltas grow with the horizon) → recompute when chunk changes.
    """
    dims = [int(i) for i in delta_dims]
    D = len(dims)
    H = int(chunk_size)
    n = 0
    s = np.zeros(D, dtype=np.float64)
    ss = np.zeros(D, dtype=np.float64)
    mn = np.full(D, np.inf, dtype=np.float64)
    mx = np.full(D, -np.inf, dtype=np.float64)
    offs = np.arange(H)
    for _ep, A, S in _load_episode_action_state(root, episodes):
        T = A.shape[0]
        Ad = A[:, dims]
        Sd = S[:, dims]
        for t0 in range(T):
            idx = np.minimum(t0 + offs, T - 1)
            d = Ad[idx] - Sd[t0]
            s += d.sum(axis=0)
            ss += (d * d).sum(axis=0)
            n += H
            mn = np.minimum(mn, d.min(axis=0))
            mx = np.maximum(mx, d.max(axis=0))
    if n == 0:
        raise ValueError("compute_delta_action_stats: no frames found for the given episodes")
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean * mean, 0.0))
    return {"mean": mean, "std": std, "min": mn, "max": mx}


def _estimate_state_noise_floor(root: Path, episodes: list[int] | None, dims: list[int]) -> np.ndarray:
    """Automatic, task-agnostic estimate of the proprioception measurement-noise std per dim.

    Fixed rule (no per-task tuning): the second difference of a smooth trajectory is ~0, so
    its robust scale is dominated by sensor noise. For iid noise σ, ``var(s[t+1]-2s[t]+s[t-1])
    = 6σ²`` → ``σ ≈ robust_std(second_diff) / √6``, with ``robust_std = 1.4826 · MAD`` (median
    over motion-dominated frames is suppressed by the MAD). This tracks the SENSOR/robot, not
    the task, so the same rule generalises across tasks on the same robot. Returns σ per dim.
    """
    dims = [int(i) for i in dims]
    acc: list[np.ndarray] = [[] for _ in dims]  # type: ignore[list-item]
    for _ep, _A, S in _load_episode_action_state(root, episodes):
        if S.shape[0] < 3:
            continue
        s2 = S[2:, dims] - 2.0 * S[1:-1, dims] + S[:-2, dims]  # (T-2, D)
        for j in range(len(dims)):
            acc[j].append(s2[:, j])
    sigma = np.zeros(len(dims), dtype=np.float64)
    for j in range(len(dims)):
        if not acc[j]:
            continue
        v = np.concatenate(acc[j])
        mad = np.median(np.abs(v - np.median(v)))
        sigma[j] = 1.4826 * mad / np.sqrt(6.0)
    return np.maximum(sigma, 1e-6)  # never zero (would defeat the margin floor)


def compute_delta_perhorizon_stats(
    root: Path,
    episodes: list[int] | None,
    chunk_size: int,
    delta_dims: list[int],
    q_low: float = 0.01,
    q_high: float = 0.99,
    rotation_dims: list[int] | None = None,
    time_warp_gamma: float = 0.0,
    time_warp_slope: float = 0.0,
    time_warp_max_speed: float = 0.0,
    time_warp_hold: float = 0.0,
) -> dict[str, np.ndarray]:
    """Per-(offset k, dim) robust scale for delta normalization (μ=0, quantile + noise floor).

    ``delta[t0, k, i] = action[t0 + k, i] - state[t0, i]`` (tail padded by repeat), as in
    ``compute_delta_action_stats`` — but kept SEPARATELY per offset k so early (executed)
    offsets, whose deltas are far smaller, get their own scale instead of one pooled std that
    is dominated by the far horizon.

    For each (k, j):  ``half[k,j] = max(|Q_low|, |Q_high|)``  (symmetric half-range about 0;
    max of the two sides so the [-1,1] clip never over-cuts one direction). The final scale
    folds in the measurement-noise floor as a soft margin (noise model, not a magic constant):
        ``h[k,j] = √( half[k,j]² + σ_noise[j]² )``.
    Returns ``{h (H,D), half (H,D), sigma_noise (D,)}``.
    """
    dims = [int(i) for i in delta_dims]
    D = len(dims)
    H = int(chunk_size)
    rot_starts = rotation_triplet_starts(dims, rotation_dims or [])
    warp_g = float(time_warp_gamma) if time_warp_gamma and time_warp_gamma > 1.0 else 0.0
    warp_s = float(time_warp_slope) if time_warp_slope and time_warp_slope > 0.0 else 0.0
    warp = warp_g or warp_s
    # SO(3) deltas are batched matrix ops — a GPU pays off at dataset scale.
    device = "cuda" if (rot_starts and torch.cuda.is_available()) else "cpu"
    per_k: list[list[np.ndarray]] = [[] for _ in range(H)]
    for _ep, A, S in _load_episode_action_state(root, episodes):
        T = A.shape[0]
        if warp:
            # Time-warped targets: EXACTLY the training wrapper's math — warp_positions +
            # sample_action_at_positions are the single source of truth for both paths
            # (see TimeWarpChunkWrapper). Triggers are not delta dims, so no hold_dims.
            Ad = torch.as_tensor(A[:, dims], dtype=torch.float32, device=device)
            Sd = torch.as_tensor(S[:, dims], dtype=torch.float32, device=device)
            pos_batch, _pad = warp_positions(
                T, np.arange(T), H, warp_g if warp_g else 1.0,
                slope=warp_s, max_speed=float(time_warp_max_speed),
                hold=float(time_warp_hold),
            )
            for k in range(H):
                targets = sample_action_at_positions(Ad, pos_batch[:, k], rot_starts)
                d = rotation_aware_delta(targets, Sd, rot_starts)
                per_k[k].append(d.cpu().numpy())
            continue
        if rot_starts:
            Ad = torch.as_tensor(A[:, dims], dtype=torch.float32, device=device)
            Sd = torch.as_tensor(S[:, dims], dtype=torch.float32, device=device)
            base_t = torch.arange(T, device=device)
            for k in range(H):
                idx = torch.clamp(base_t + k, max=T - 1)
                d = rotation_aware_delta(Ad[idx], Sd, rot_starts)
                per_k[k].append(d.cpu().numpy())
            continue
        Ad, Sd = A[:, dims], S[:, dims]
        base = np.arange(T)
        for k in range(H):
            idx = np.minimum(base + k, T - 1)
            per_k[k].append(Ad[idx] - Sd)  # (T, D)
    if not per_k[0]:
        raise ValueError("compute_delta_perhorizon_stats: no frames found for the given episodes")
    half = np.zeros((H, D), dtype=np.float64)
    for k in range(H):
        dk = np.concatenate(per_k[k], axis=0)  # (N, D)
        qlo = np.quantile(dk, q_low, axis=0)
        qhi = np.quantile(dk, q_high, axis=0)
        half[k] = np.maximum(np.abs(qlo), np.abs(qhi))
    sigma_noise = _estimate_state_noise_floor(root, episodes, dims)
    h = np.sqrt(half * half + (sigma_noise[None, :] ** 2))
    return {"h": h, "half": half, "sigma_noise": sigma_noise}


def _set_identity_action_stats_for_delta(dataset, delta_dims) -> None:
    """Set meta.stats['action'] to IDENTITY (mean=0, std=1, min=-1, max=1) on the delta dims,
    so lerobot's per-dim MEAN_STD normalizer leaves them untouched — the per-horizon
    normalization is applied in ``DeltaActionWrapper`` instead. Absolute dims keep their stats."""
    stats = getattr(getattr(dataset, "meta", None), "stats", None)
    if not stats or "action" not in stats:
        raise RuntimeError("dataset has no meta.stats['action'] to set identity for delta action")
    dims = [int(i) for i in delta_dims]
    ident = {"mean": 0.0, "std": 1.0, "min": -1.0, "max": 1.0}
    st = stats["action"]
    for key, val in ident.items():
        if key not in st or st[key] is None:
            continue
        orig = st[key]
        arr = np.asarray(orig.cpu() if isinstance(orig, torch.Tensor) else orig, dtype=np.float64).copy()
        arr[dims] = val
        if isinstance(orig, torch.Tensor):
            st[key] = torch.as_tensor(arr, dtype=orig.dtype, device=orig.device)
        else:
            st[key] = arr.astype(np.asarray(orig).dtype)


def _override_action_stats_for_delta(dataset, root, episodes, chunk_size, delta_dims) -> None:
    """Overwrite the delta dims of ``dataset.meta.stats['action']`` with delta-space stats
    (absolute dims keep their original stats). Preserves the original array type."""
    stats = getattr(getattr(dataset, "meta", None), "stats", None)
    if not stats or "action" not in stats:
        raise RuntimeError("dataset has no meta.stats['action'] to override for delta action")
    dstats = compute_delta_action_stats(Path(root), episodes, chunk_size, delta_dims)
    dims = [int(i) for i in delta_dims]
    st = stats["action"]
    for key in ("mean", "std", "min", "max"):
        if key not in st or st[key] is None:
            continue
        orig = st[key]
        arr = np.asarray(orig.cpu() if isinstance(orig, torch.Tensor) else orig, dtype=np.float64).copy()
        arr[dims] = dstats[key]
        if isinstance(orig, torch.Tensor):
            st[key] = torch.as_tensor(arr, dtype=orig.dtype, device=orig.device)
        else:
            st[key] = arr.astype(np.asarray(orig).dtype)


def _slice_last_dim(value, dims: list[int]):
    """Slice the last axis of a stats array/tensor, preserving its type; scalars pass through."""
    if torch.is_tensor(value):
        return value[..., dims] if value.dim() >= 1 and value.shape[-1] > max(dims) else value
    arr = np.asarray(value)
    if arr.ndim >= 1 and arr.shape[-1] > max(dims):
        return arr[..., dims]
    return value


def apply_feature_subset(dataset, state_action_dims: list[int] | None, image_keys: list[str] | None) -> None:
    """In-place metadata surgery for single-arm (or otherwise reduced) training.

    ``image_keys``: cameras to KEEP — the others are deleted from meta.info features, so
    ``meta.video_keys`` excludes them and __getitem__ never decodes their videos (a
    post-hoc key drop would still pay 3x decode).
    ``state_action_dims``: indices (original layout, shared by state and action) to keep —
    shapes/names/STATS are sliced here; the per-sample tensors are sliced by
    ``FeatureSubsetWrapper``. All downstream dim configs (delta/rotation/gripper) are then
    expressed in the SLICED space; offline delta stats must read the ORIGINAL parquet
    columns via this mapping (see hsg/train.py).
    """
    feats = dataset.meta.info["features"]
    if image_keys is not None:
        keep = set(image_keys)
        cam_keys = [k for k, v in feats.items() if v.get("dtype") in ("video", "image")]
        unknown = keep - set(cam_keys)
        if unknown:
            raise ValueError(f"image_keys not in dataset cameras {cam_keys}: {sorted(unknown)}")
        for k in cam_keys:
            if k not in keep:
                del feats[k]
                if dataset.meta.stats:
                    dataset.meta.stats.pop(k, None)
    if state_action_dims:
        dims = [int(i) for i in state_action_dims]
        for key in ("observation.state", "action"):
            f = feats[key]
            if max(dims) >= int(f["shape"][-1]):
                raise ValueError(f"state_action_dims {dims} out of range for {key} shape {f['shape']}")
            f["shape"] = [len(dims)]
            if f.get("names"):
                f["names"] = [f["names"][i] for i in dims]
            st = (dataset.meta.stats or {}).get(key)
            if st:
                for sk in list(st.keys()):
                    st[sk] = _slice_last_dim(st[sk], dims)


class FeatureSubsetWrapper(Dataset):
    """Per-sample companion of ``apply_feature_subset``: slices observation.state and
    action to the kept dims (metadata/stats were already sliced). Wraps the RAW
    LeRobotDataset, BEFORE any delta/gripper wrapper (those operate in the sliced space)."""

    def __init__(self, base, dims: list[int]):
        self.base = base
        self.dims = [int(i) for i in dims]

    def __len__(self) -> int:
        return len(self.base)

    def __getattr__(self, name: str):
        return getattr(self.base, name)

    def __getitem__(self, idx: int) -> dict:
        sample = self.base[idx]
        sample["observation.state"] = sample["observation.state"][..., self.dims]
        sample["action"] = sample["action"][..., self.dims]
        return sample


class DeltaActionWrapper(Dataset):
    """Converts absolute arm-joint action targets into deltas relative to the current
    proprioceptive state (``action[t, i] -= observation.state[i]`` for delta dims); gripper
    and base dims stay absolute. state[0:16] shares action's joint order, so state[i] is the
    base for action dim i. Inference adds the state back (in the serving code).

    When ``norm_scale`` (a ``(chunk_size, len(delta_dims))`` tensor of per-(offset, dim) scales
    ``h``) is given, the raw delta is ALSO per-horizon normalized in place — μ=0, quantile+noise
    scale — as ``D̂ = clip(D / h, -1, 1)``, and meta.stats['action'] is set to identity on the
    delta dims (see ``_set_identity_action_stats_for_delta``) so the policy normalizer is a
    no-op on them. ``norm_scale=None`` ⇒ legacy raw delta normalized by the single pooled std.

    ``rotation_dims`` (EEF axis-angle dims, [rx,ry,rz] triplets): the delta for those dims is
    the SO(3) relative rotation ``hsg.rotation.delta_axis_angle`` instead of subtraction;
    inference restores symmetrically with ``apply_delta_axis_angle`` (in the serving code)."""

    def __init__(self, base, delta_dims: list[int], norm_scale: torch.Tensor | None = None,
                 rotation_dims: list[int] | None = None):
        self.base = base
        self.delta_dims = [int(i) for i in delta_dims]
        self.norm_scale = None if norm_scale is None else torch.as_tensor(norm_scale, dtype=torch.float32)
        self.rotation_dims = [int(i) for i in (rotation_dims or [])]
        self._rot_starts = rotation_triplet_starts(self.delta_dims, self.rotation_dims)

    def __len__(self) -> int:
        return len(self.base)

    def __getattr__(self, name: str):
        return getattr(self.base, name)

    def __getitem__(self, idx: int) -> dict:
        sample = self.base[idx]
        action = sample["action"]
        state = sample["observation.state"]
        base = state[self.delta_dims].to(action.dtype)
        action = action.clone()
        delta = rotation_aware_delta(action[:, self.delta_dims], base, self._rot_starts)
        if self.norm_scale is not None:
            h = self.norm_scale.to(action.dtype)  # (chunk, n_delta_dims)
            delta = torch.clamp(delta / h, -1.0, 1.0)
        action[:, self.delta_dims] = delta
        sample["action"] = action
        return sample


def make_dataset(
    root: str | Path,
    chunk_size: int,
    *,
    repo_id: str | None = None,
    max_duration_seconds: float | None = None,
    episode_selection: Literal["prefix", "random"] = "prefix",
    seed: int = 0,
    episodes: list[int] | None = None,
    heatmap_camera_keys: list[str] | None = None,
    heatmap_root: str | Path | None = None,
    heatmap_skip_zero_frames: bool = False,
    delta_action_dims: list[int] | None = None,
    delta_norm_scale=None,
    delta_rotation_dims: list[int] | None = None,
    gripper_dims: list[int] | None = None,
    state_action_dims: list[int] | None = None,
    image_keys: list[str] | None = None,
    time_warp_gamma: float = 0.0,
    time_warp_slope: float = 0.0,
    time_warp_max_speed: float = 0.0,
    time_warp_hold: float = 0.0,
) -> tuple[Dataset, dict]:
    """Build a LeRobotDataset from a local lerobot v3.0 directory.

    Args:
        root: Local directory containing `meta/`, `data/`, `videos/`.
        chunk_size: action chunk_size — controls `delta_timestamps['action']`.
        repo_id: Identifier passed to LeRobotDataset; defaults to "local/<dir-name>".
        max_duration_seconds: If set, keeps only episodes summing to ≤ this many seconds.
            Ignored when `episodes` is given.
        episode_selection: "prefix" (deterministic) or "random" (uses `seed`).
        seed: RNG seed for random selection.
        episodes: Explicit episode index list. Overrides `max_duration_seconds` /
            `episode_selection` (useful for train/val splits computed by the caller).

    Returns:
        (dataset, info) where info is the raw info.json dict plus a `_subset` entry
        summarising the active episode selection.
    """
    root = Path(root)
    info = _load_dataset_info(root)
    fps = int(info["fps"])
    if repo_id is None:
        repo_id = f"local/{root.name}"

    info["_subset"] = {
        "max_duration_seconds": max_duration_seconds,
        "selection": episode_selection,
        "seed": seed,
        "episodes": None,
        "num_frames": int(info["total_frames"]),
        "duration_seconds": float(info["total_frames"]) / fps,
    }
    if episodes is not None:
        ep_df = _load_episodes_meta(root)
        kept_frames = int(ep_df.loc[ep_df["episode_index"].isin(episodes), "length"].sum())
        info["_subset"].update(
            episodes=list(episodes), num_frames=kept_frames, duration_seconds=kept_frames / fps
        )
    elif max_duration_seconds is not None:
        ep_df = _load_episodes_meta(root)
        episodes = pick_episodes_for_duration(
            ep_df, fps=fps, max_seconds=max_duration_seconds, selection=episode_selection, seed=seed
        )
        kept_frames = int(ep_df.loc[ep_df["episode_index"].isin(episodes), "length"].sum())
        info["_subset"].update(
            episodes=episodes, num_frames=kept_frames, duration_seconds=kept_frames / fps
        )

    # imported lazily so helpers stay testable. lerobot 0.5.x exports it at the package
    # root; 0.4.3 only from the submodule — support both.
    try:
        from lerobot.datasets import LeRobotDataset
    except ImportError:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

    # Time warp needs a LONGER uniform action window than the chunk (worst-case advance
    # is the max start speed in raw frames per step); TimeWarpChunkWrapper reduces it back
    # to chunk_size rows. Remaining-ramp mode (slope): the worst case is the LONGEST kept
    # episode's start speed, min(1 + slope·(L−1), max_speed).
    warp_g = bool(time_warp_gamma and float(time_warp_gamma) > 1.0)
    warp_s = bool(time_warp_slope and float(time_warp_slope) > 0.0)
    if warp_g and warp_s:
        raise ValueError("time_warp_gamma and time_warp_slope are mutually exclusive.")
    warp_on = warp_g or warp_s
    if warp_s:
        ep_df_w = _load_episodes_meta(root)
        if episodes is not None:
            ep_df_w = ep_df_w[ep_df_w["episode_index"].isin(episodes)]
        s_start = 1.0 + float(time_warp_slope) * max(
            float(int(ep_df_w["length"].max()) - 1) - float(time_warp_hold), 0.0
        )
        if time_warp_max_speed and float(time_warp_max_speed) > 1.0:
            s_start = min(s_start, float(time_warp_max_speed))
        action_window = int(np.ceil((chunk_size - 1) * s_start)) + 2
    elif warp_g:
        action_window = int(np.ceil((chunk_size - 1) * float(time_warp_gamma))) + 2
    else:
        action_window = chunk_size
    delta_timestamps = make_act_delta_timestamps(fps, action_window)
    dataset = LeRobotDataset(
        repo_id,
        root=root,
        episodes=episodes,
        delta_timestamps=delta_timestamps,
    )

    # Feature subset (e.g. right-arm-only): camera drop + state/action dim slice. Applied
    # FIRST so every wrapper/stat below operates in the sliced space.
    if state_action_dims or image_keys is not None:
        apply_feature_subset(dataset, state_action_dims, image_keys)
        if state_action_dims:
            dataset = FeatureSubsetWrapper(dataset, state_action_dims)

    # Delta action — set ACTION normalization stats on the base dataset (computed on the CLEAN
    # data). Per-horizon (delta_norm_scale given):
    # the wrapper normalizes the delta itself, so stats are IDENTITY on the delta dims. Legacy
    # (delta_norm_scale None): a single pooled delta std overrides the action stats.
    if delta_action_dims:
        if delta_norm_scale is not None:
            _set_identity_action_stats_for_delta(dataset, delta_action_dims)
        else:
            if delta_rotation_dims or warp_on:
                raise NotImplementedError(
                    "delta_rotation_dims / time_warp_gamma require the per-horizon delta "
                    "norm (identity stats); the legacy pooled-std path implements neither."
                )
            _override_action_stats_for_delta(dataset, root, episodes, chunk_size, delta_action_dims)

    # Discrete gripper head — its dims are filled by the binary head (physical [0,1]), so set
    # their action stats to IDENTITY: the (un)normalizer passes them through unchanged and the
    # BCE target reads raw [0,1]. Independent of delta mode.
    if gripper_dims:
        _set_identity_action_stats_for_delta(dataset, gripper_dims)

    # Heatmap GT — attach `<cam>.heatmap` (+ `.heatmap_valid`) per sample.
    if heatmap_camera_keys and heatmap_root is not None:
        dataset = HeatmapWrapper(
            dataset, heatmap_camera_keys, Path(heatmap_root),
            skip_zero_frames=heatmap_skip_zero_frames,
        )

    # Time-warped chunk sampling — AFTER subset/heatmap (operates in the sliced layout,
    # observation untouched) and BEFORE the delta transform (which consumes the warped
    # absolute targets unchanged).
    if warp_on:
        action_dim = int(dataset.meta.info["features"]["action"]["shape"][-1])
        rot_starts_action = rotation_triplet_starts(list(range(action_dim)), delta_rotation_dims or [])
        ep_df = _load_episodes_meta(root)
        ep_lengths = {
            int(e): int(l) for e, l in zip(ep_df["episode_index"], ep_df["length"], strict=True)
        }
        dataset = TimeWarpChunkWrapper(
            dataset, chunk_size, float(time_warp_gamma), ep_lengths,
            rot_starts_action, hold_dims=[int(i) for i in (gripper_dims or [])],
            slope=float(time_warp_slope), max_speed=float(time_warp_max_speed),
            hold=float(time_warp_hold),
        )

    # Delta value transform — OUTERMOST. Carries the per-horizon scale when given.
    if delta_action_dims:
        norm_scale = None if delta_norm_scale is None else torch.as_tensor(delta_norm_scale, dtype=torch.float32)
        dataset = DeltaActionWrapper(
            dataset, delta_action_dims, norm_scale=norm_scale, rotation_dims=delta_rotation_dims
        )

    return dataset, info


# ---------------------------------------------------------------------------
# v3: language commands (paraphrase augmentation + held-out / swapped val views)
# ---------------------------------------------------------------------------

LANGUAGE_MODES = ("train", "original", "heldout", "swap")


def dataset_tasks(dataset) -> list[str]:
    """The dataset's task strings (lerobot ``meta.tasks`` index), stripped, sorted."""
    return sorted(str(t).strip() for t in dataset.meta.tasks.index)


def episode_tasks(root: str | Path, episodes: list[int] | None) -> list[str]:
    """Distinct task strings of the given episodes (all episodes when None), sorted."""
    ep_df = _load_episodes_meta(Path(root))
    if episodes is not None:
        ep_df = ep_df[ep_df["episode_index"].isin(list(episodes))]
    out = set()
    for t in ep_df["tasks"]:
        for x in ([t] if isinstance(t, str) else list(t)):
            out.add(str(x).strip())
    return sorted(out)


def load_paraphrases(path: str | Path, tasks: list[str]) -> dict[str, dict[str, list[str]]]:
    """Read a paraphrase file and validate it against the dataset's task strings.

    Format (JSON), keyed by the EXACT dataset task string::

        {"pick up the cup": {"train": ["grab the cup", ...], "heldout": ["could you lift the cup"]},
         "put down the tray": ["set the tray down", ...]}          # a plain list = all train

    ``train`` paraphrases are mixed into training (drawn per sample); ``heldout`` ones are
    never trained on and score language generalization offline (val_para). An optional
    ``hard`` list is for closed-loop evaluation only and is ignored here. Returns
    ``{task: {"train": [...], "heldout": [...]}}`` for every dataset task (tasks absent from
    the file get empty lists). Raises on keys that match no dataset task (typo guard) and on
    a paraphrase listed under two tasks, or equal to another task's original string.
    """
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a JSON object keyed by task string")
    task_set = set(tasks)
    unknown = sorted(k for k in (str(k).strip() for k in raw) if k not in task_set)
    if unknown:
        raise ValueError(
            f"{path}: {len(unknown)} key(s) match no dataset task, e.g. {unknown[:3]} "
            f"(dataset tasks: {tasks[:5]}{' ...' if len(tasks) > 5 else ''})"
        )
    out = {t: {"train": [], "heldout": []} for t in tasks}
    for k, v in raw.items():
        k = str(k).strip()
        entry = {"train": v} if isinstance(v, list) else dict(v)
        # "hard": closed-loop-eval-only commands (scripts/libero_eval.py --mode hard), ignored here.
        bad = set(entry) - {"train", "heldout", "hard"}
        if bad:
            raise ValueError(f"{path}: task {k!r} has unknown field(s) {sorted(bad)}")
        for split in ("train", "heldout"):
            seen = set(out[k][split])
            for p in entry.get(split, []) or []:
                p = str(p).strip()
                if p and p != k and p not in seen:
                    out[k][split].append(p)
                    seen.add(p)
    owner: dict[str, str] = {t: t for t in tasks}
    for t, e in out.items():
        for p in e["train"] + e["heldout"]:
            if p in owner and owner[p] != t:
                raise ValueError(
                    f"{path}: paraphrase {p!r} of task {t!r} collides with task {owner[p]!r}"
                )
            owner[p] = t
    return out


class LanguageWrapper(Dataset):
    """Sets ``sample["task"]`` — the language command the policy sees — per ``mode``:

      train     uniform draw over [original] + its train paraphrases, fresh every access
      original  the dataset's own task string
      heldout   a held-out paraphrase (deterministic per index); tasks with none are kept
                original — the score of this view is the offline language-generalization
                monitor (unseen phrasings of known tasks)
      swap      ANOTHER task's original string (deterministic per index) — the loss gap to
                ``original`` measures how much the policy actually uses the command

    Wrap OUTERMOST: every inner wrapper passes the lerobot ``task`` field through.
    """

    def __init__(self, base, mode: str, paraphrases: dict[str, dict[str, list[str]]] | None = None,
                 tasks: list[str] | None = None):
        """``tasks``: the swap pool (default: every task in the dataset meta). Pass the
        tasks the run actually trains on so a swap never picks a filtered-out task."""
        if mode not in LANGUAGE_MODES:
            raise ValueError(f"mode must be one of {LANGUAGE_MODES}, got {mode!r}")
        self.base = base
        self.mode = mode
        self.paraphrases = paraphrases or {}
        self.tasks = sorted(str(t).strip() for t in tasks) if tasks is not None else dataset_tasks(base)
        if mode == "swap" and len(self.tasks) < 2:
            raise ValueError("swap view needs at least two distinct tasks")

    def __len__(self) -> int:
        return len(self.base)

    def __getattr__(self, name: str):
        return getattr(self.base, name)

    def command(self, task: str, idx: int) -> str:
        task = str(task).strip()
        if self.mode == "original":
            return task
        if self.mode == "train":
            pool = [task] + self.paraphrases.get(task, {}).get("train", [])
            return pool[int(torch.randint(len(pool), ()))] if len(pool) > 1 else task
        if self.mode == "heldout":
            pool = self.paraphrases.get(task, {}).get("heldout", [])
            return pool[idx % len(pool)] if pool else task
        others = [t for t in self.tasks if t != task]  # swap
        return others[idx % len(others)]

    def __getitem__(self, idx: int) -> dict:
        sample = self.base[idx]
        sample["task"] = self.command(sample["task"], idx)
        return sample


def _as_int(value) -> int:
    if torch.is_tensor(value):
        return int(value.flatten()[0].item())
    if isinstance(value, np.ndarray):
        return int(value.flat[0])
    return int(value)


class HeatmapWrapper(Dataset):
    """Attaches ``<image_key>.heatmap`` (+ ``.heatmap_valid``) to each sample.

    Layout on disk (one file per episode, mmap'd):
        {heatmap_root}/{image_key}/episode_{episode_index:06d}.npy
    shape (episode_length, H, W), float32 in [0, 1] (uint8 0..255 is rescaled at read time).

    When the per-episode ``.npy`` is absent we emit a zero placeholder plus
    ``<image_key>.heatmap_valid = 0.0`` so the aux loss can MASK that (sample, camera) out.
    Present-but-all-zero frames stay valid (=1.0) by default: a "no target here" negative.

    ``skip_zero_frames=True`` ALSO masks those all-zero frames (valid=0.0): the zero
    frames are an indistinguishable mix of true negatives (target out of view) and
    DETECTOR DROPOUTS (target visible but missed — false-negative supervision that
    teaches contradictory mappings; ~48% zero frames measured on one recording). Since the heatmap
    is aux-only (the head's output is never consumed at inference), the positive
    localization signal is all that matters — masking every zero frame keeps only
    clean supervision at the cost of losing true negatives (harmless for aux-only use).
    """

    #: Open per-episode memmaps kept per process (each DataLoader worker has its own copy).
    #: Every memmap holds one file descriptor, so an unbounded cache ran into the open-file
    #: limit (default 1024) after ~1,000 heatmap episodes ("OSError: [Errno 24] Too many open
    #: files" in a DataLoader worker). LRU: the least recently used
    #: map is dropped beyond this size; re-opening an .npy header is cheap.
    MMAP_CACHE_SIZE = 128

    def __init__(self, base, cam_keys: list[str], heatmap_root: Path,
                 skip_zero_frames: bool = False, cache_size: int | None = None):
        self.base = base
        self.cam_keys = list(cam_keys)
        self.heatmap_root = Path(heatmap_root)
        self.skip_zero_frames = bool(skip_zero_frames)
        self._cache_size = max(1, int(cache_size or self.MMAP_CACHE_SIZE))
        self._mmap_cache: OrderedDict[tuple[str, int], np.ndarray | None] = OrderedDict()
        self._hw = self._discover_hw()

    def _discover_hw(self) -> tuple[int, int]:
        """Peek at any available heatmap file to learn the (H, W) of the GT maps."""
        candidates = [self.heatmap_root / c for c in self.cam_keys] + [self.heatmap_root]
        for base_dir in candidates:
            if not base_dir.exists():
                continue
            files = sorted(base_dir.glob("episode_*.npy")) or sorted(
                base_dir.glob("*/episode_*.npy")
            )
            if files:
                arr = np.load(files[0], mmap_mode="r")
                return int(arr.shape[-2]), int(arr.shape[-1])
        raise FileNotFoundError(
            f"No heatmap .npy found under {self.heatmap_root} for cameras {self.cam_keys}"
        )

    def __len__(self) -> int:
        return len(self.base)

    def __getattr__(self, name: str):
        # Forward attribute lookups (fps, stats, features, meta...) to the wrapped dataset.
        # __getattr__ only fires when normal lookup fails, so wrapper-owned attrs win.
        return getattr(self.base, name)

    def __getitem__(self, idx: int) -> dict:
        sample = self.base[idx]
        ep_idx = _as_int(sample["episode_index"])
        frame_idx = _as_int(sample["frame_index"])
        for cam_key in self.cam_keys:
            arr = self._load(cam_key, ep_idx)
            if arr is None:
                h, w = self._hw
                sample[f"{cam_key}.heatmap"] = torch.zeros(h, w, dtype=torch.float32)
                sample[f"{cam_key}.heatmap_valid"] = torch.tensor(0.0, dtype=torch.float32)
            else:
                # Copy the (H, W) frame out of the memmap so no sample keeps the map (and its
                # file descriptor) alive after the LRU drops it.
                frame = np.array(arr[frame_idx])
                if frame.dtype == np.uint8:
                    frame = frame.astype(np.float32) / 255.0
                valid = 1.0
                if self.skip_zero_frames and float(frame.max()) <= 0.0:
                    valid = 0.0  # all-zero frame: possible detector dropout → no supervision
                sample[f"{cam_key}.heatmap"] = torch.from_numpy(frame).float()
                sample[f"{cam_key}.heatmap_valid"] = torch.tensor(valid, dtype=torch.float32)
        return sample

    def _load(self, cam_key: str, episode_idx: int) -> np.ndarray | None:
        """mmap the per-episode heatmap, or None if the label file is absent (bounded LRU cache)."""
        cache_key = (cam_key, episode_idx)
        if cache_key in self._mmap_cache:
            self._mmap_cache.move_to_end(cache_key)
            return self._mmap_cache[cache_key]
        path = self.heatmap_root / cam_key / f"episode_{episode_idx:06d}.npy"
        arr = np.load(path, mmap_mode="r") if path.exists() else None
        self._mmap_cache[cache_key] = arr
        while len(self._mmap_cache) > self._cache_size:
            self._mmap_cache.popitem(last=False)  # last reference gone -> mmap and its fd close
        return arr


if __name__ == "__main__":
    # Quick smoke test (python -m hsg.data --root <dataset>): load 30 min of a dataset and
    # print the first sample's structure.
    import argparse

    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="dataset/my_dataset")
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--minutes", type=float, default=30.0)
    parser.add_argument("--selection", choices=["prefix", "random"], default="prefix")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    dataset, info = make_dataset(
        root=args.root,
        chunk_size=args.chunk_size,
        max_duration_seconds=args.minutes * 60,
        episode_selection=args.selection,
        seed=args.seed,
    )

    subset = info["_subset"]
    print(
        f"Loaded {subset['num_frames']} frames "
        f"({subset['duration_seconds'] / 60:.1f} min) "
        f"across {len(subset['episodes']) if subset['episodes'] else info['total_episodes']} episodes"
    )
    sample = dataset[0]
    for k, v in sample.items():
        if torch.is_tensor(v):
            print(f"  {k}: tensor{tuple(v.shape)} {v.dtype}")
        else:
            print(f"  {k}: {type(v).__name__}")
