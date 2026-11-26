"""Interval-aware target-object heatmap generation for HSG — **SAM 2 point-prompt** variant.

This replaces the earlier SAM 3 text-prompt tracker with a
SAM 2 **point-prompt** video tracker. Experiments showed SAM 2 tracks a specific
instance more reliably than SAM 3's text prompt, and its click-to-segment interface
lets us pin the *exact* target object instead of relying on "closest mask to the
gripper anchor" disambiguation.

Idea (per grasp interval):

  1) **Detect the grasp moment** from the gripper joint state (open→close→open).
     The frame where the gripper is fully closed ("peak") is when the block is
     clamped and most clearly visible in the wrist cam.

  2) **Point-prompt SAM 2 at that frame**: a single positive click at a configured
     image coordinate (``--point-xy-frac``, where the grasped object appears in the
     wrist view) selects the target instance precisely.

  3) **Propagate both directions from the grasp frame**:
       - forward  (reverse=False): the post-grasp phase (lifting / placing).
       - backward (reverse=True):  the approach phase, before the gripper closed.
     SAM 2's streaming memory makes this bidirectional-from-an-edit-frame pass the
     canonical, well-supported mode (no chunking / centroid-continuity hacks).

  4) For **multi-grasp episodes** each interval owns a temporal *territory*. Default
     (``--territory release``): interval i owns ``[release_{i-1}, release_i)``
     — a grasp's mask covers exactly the approach + carry of ITS object and STOPS the
     moment the gripper opens: releasing an object ends that object's sub-task, so the
     frames after release belong to the NEXT target (multi-task consistent). Frames
     after the LAST release stay unmasked (all-zero → frame-masked in training via
     --heatmap-skip-zero-frames; the end-signal gripper flip owns "stop" supervision).
     The click anchor stays at ``peak`` (object clamped & most visible — clicking at
     release would seed SAM 2 on an occluded/placed object); propagation is simply
     BOUNDED by the release moments. Legacy midpoint splitting: ``--territory midpoint``.

Output layout (consumed by ``HeatmapWrapper`` in ``hsg/data.py``):
    {out_root}/{camera_key}/episode_{episode_index:06d}.npy
    shape  : (T, H, W)      dtype: uint8 in 0..255   (HeatmapWrapper rescales to [0,1])

Frames outside any detected interval — or where SAM 2 loses the object — get a zero
heatmap (no spatial signal).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------


def _load_info(root: Path) -> dict:
    with open(root / "meta" / "info.json") as f:
        return json.load(f)


def _load_episodes_meta(root: Path) -> pd.DataFrame:
    files = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No episode metadata under {root}/meta/episodes/")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _camera_image_size(info: dict, cam_key: str) -> tuple[int, int]:
    feats = info["features"]
    if cam_key not in feats:
        raise KeyError(f"{cam_key!r} not in info.json features")
    shape = feats[cam_key]["shape"]
    return int(shape[0]), int(shape[1])


def _episode_video_path(root: Path, cam_key: str, ep_row: pd.Series) -> tuple[Path, float, float]:
    chunk = int(ep_row[f"videos/{cam_key}/chunk_index"])
    fileno = int(ep_row[f"videos/{cam_key}/file_index"])
    fr = float(ep_row[f"videos/{cam_key}/from_timestamp"])
    to = float(ep_row[f"videos/{cam_key}/to_timestamp"])
    return (
        root / "videos" / cam_key / f"chunk-{chunk:03d}" / f"file-{fileno:03d}.mp4",
        fr,
        to,
    )


def _load_episode_state(root: Path, ep_row: pd.Series) -> np.ndarray:
    """Returns observation.state for one episode as (T, state_dim) numpy."""
    chunk = int(ep_row["data/chunk_index"])
    fileno = int(ep_row["data/file_index"])
    path = root / "data" / f"chunk-{chunk:03d}" / f"file-{fileno:03d}.parquet"
    df = pd.read_parquet(path, columns=["episode_index", "frame_index", "observation.state"])
    df = df[df.episode_index == int(ep_row["episode_index"])].sort_values("frame_index")
    return np.stack(df["observation.state"].to_numpy()).astype(np.float32)


def _load_episode_frames(video_path: Path, from_ts: float, to_ts: float, fps: float) -> np.ndarray:
    from torchcodec.decoders import VideoDecoder

    decoder = VideoDecoder(str(video_path), dimension_order="NHWC")
    start = int(round(from_ts * fps))
    stop = int(round(to_ts * fps))
    total = int(decoder.metadata.num_frames)
    stop = min(stop, total)
    if start >= stop:
        return np.empty((0, 0, 0, 3), dtype=np.uint8)
    batch = decoder.get_frames_in_range(start=start, stop=stop)
    return batch.data.cpu().numpy()


def _load_episode_image_frames(root: Path, cam_key: str, ep_row: pd.Series) -> np.ndarray:
    """Frames of an ``image``-dtype camera (encoded PNG/JPEG stored in the data parquet,
    e.g. ``lerobot/libero_*_image``) → (T, H, W, 3) uint8 RGB."""
    import io

    from PIL import Image

    chunk = int(ep_row["data/chunk_index"])
    fileno = int(ep_row["data/file_index"])
    path = root / "data" / f"chunk-{chunk:03d}" / f"file-{fileno:03d}.parquet"
    df = pd.read_parquet(path, columns=["episode_index", "frame_index", cam_key])
    df = df[df.episode_index == int(ep_row["episode_index"])].sort_values("frame_index")
    return np.stack(
        [np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB")) for cell in df[cam_key]]
    )


def load_camera_frames(root: Path, info: dict, cam_key: str, ep_row: pd.Series) -> np.ndarray:
    """All frames of one episode's camera, from the mp4 (``video`` features) or the data
    parquet (``image`` features) → (T, H, W, 3) uint8 RGB."""
    if info["features"][cam_key].get("dtype") == "image":
        return _load_episode_image_frames(root, cam_key, ep_row)
    video_path, from_ts, to_ts = _episode_video_path(root, cam_key, ep_row)
    return _load_episode_frames(video_path, from_ts, to_ts, float(info["fps"]))


# ---------------------------------------------------------------------------
# Interval detection (gripper-state based; SAM-agnostic)
# ---------------------------------------------------------------------------


@dataclass
class GraspInterval:
    """Frame indices into the episode's frame array."""
    interval_start: int   # gripper open→close transition
    peak: int             # frame with the highest closedness within the interval
    interval_end: int     # gripper close→open transition (exclusive)


def gripper_closedness(state: np.ndarray, col: int, high_is_closed: bool, smoothing: int) -> np.ndarray:
    """Map gripper joint to per-frame closedness in [0, 1]. Per-episode min/max norm."""
    g = state[:, col].astype(np.float32)
    g_min, g_max = float(g.min()), float(g.max())
    rng = max(g_max - g_min, 1e-6)
    norm = (g - g_min) / rng
    cls = norm if high_is_closed else (1.0 - norm)
    if smoothing > 1:
        k = np.ones(smoothing, dtype=np.float32) / smoothing
        cls = np.convolve(cls, k, mode="same")
    return cls


def detect_grasp_intervals(closedness: np.ndarray, threshold: float) -> list[tuple[int, int, int]]:
    """Find (open→close, close→open) edges and pair them up.

    Returns a list of (interval_start, interval_end, peak) where interval_end is
    exclusive (Python-slice semantics).
    """
    closed = closedness > threshold
    diff = np.diff(closed.astype(np.int8))
    close_events = list((np.where(diff == 1)[0] + 1).tolist())
    release_events = list((np.where(diff == -1)[0] + 1).tolist())

    if closed[0]:
        close_events.insert(0, 0)
    if closed[-1]:
        release_events.append(len(closed))

    intervals: list[tuple[int, int, int]] = []
    while close_events and release_events:
        t_close = close_events.pop(0)
        while release_events and release_events[0] <= t_close:
            release_events.pop(0)
        if not release_events:
            t_release = len(closed)
        else:
            t_release = release_events.pop(0)
        if t_close < t_release:
            peak = t_close + int(np.argmax(closedness[t_close:t_release]))
            intervals.append((t_close, t_release, peak))
    return intervals


# ---------------------------------------------------------------------------
# SAM 2 point-prompt video tracker
# ---------------------------------------------------------------------------


class SAM2PointTracker:
    """SAM 2 video tracker driven by a single positive point click.

    A fresh video session is opened over a slice of frames; one positive point is
    added at the grasp frame to select the target instance, and the mask is then
    propagated forward and backward from that frame. Returns per-frame boolean masks
    at the output resolution plus a per-frame ``hits`` flag (object present).
    """

    def __init__(
        self,
        model_id: str,
        device: str,
        dtype: str,
        hf_token: str | None,
        min_score_logit: float,
    ):
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.hf_token = (
            hf_token
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        )
        self.min_score_logit = float(min_score_logit)
        self._model = None
        self._processor = None
        self._torch_dtype = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import Sam2VideoModel, Sam2VideoProcessor  # type: ignore
        import torch

        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        if self.dtype not in dtype_map:
            raise ValueError(f"Unsupported dtype: {self.dtype}")
        self._torch_dtype = dtype_map[self.dtype]
        self._model = (
            Sam2VideoModel.from_pretrained(self.model_id, token=self.hf_token)
            .to(self.device, dtype=self._torch_dtype)
            .eval()
        )
        self._processor = Sam2VideoProcessor.from_pretrained(self.model_id, token=self.hf_token)

    def track_from_point(
        self,
        frames: np.ndarray,          # (N, H, W, 3) uint8 RGB (one territory slice)
        grasp_local_idx: int,        # index of the grasp frame inside `frames`
        points_xy: list[tuple[float, float]],  # positive clicks in image px (x, y); a cluster
                                               # spanning the object segments the WHOLE object
                                               # (a single point can latch onto one stud only).
        image_hw: tuple[int, int],
        out_hw: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Click at ``grasp_local_idx`` then propagate both directions.

        Returns ``masks`` (N, H_out, W_out) bool and ``hits`` (N,) bool.
        """
        self._load()
        import torch

        n = len(frames)
        h_out, w_out = out_hw
        h_img, w_img = image_hw
        masks = np.zeros((n, h_out, w_out), dtype=bool)
        hits = np.zeros(n, dtype=bool)
        if n == 0:
            return masks, hits

        grasp_local_idx = int(max(0, min(grasp_local_idx, n - 1)))
        pts = [
            [float(np.clip(x, 0, w_img - 1)), float(np.clip(y, 0, h_img - 1))]
            for (x, y) in points_xy
        ]

        with torch.inference_mode():
            session = self._processor.init_video_session(
                video=[frames[i] for i in range(n)],
                inference_device=self.device,
                processing_device="cpu",
                video_storage_device="cpu",
                dtype=self._torch_dtype,
            )
            # Positive click(s) on the target object at the grasp frame. A cluster spanning
            # the object (vs one point) makes SAM 2 segment the WHOLE object, not one stud.
            # Point/label nesting: [batch][object][point][xy] / [batch][object][label].
            self._processor.add_inputs_to_inference_session(
                inference_session=session,
                frame_idx=grasp_local_idx,
                obj_ids=1,
                input_points=[[pts]],
                input_labels=[[[1] * len(pts)]],
            )

            # Propagate forward (grasp→end) then backward (grasp→start) from the click.
            for reverse in (False, True):
                for out in self._model.propagate_in_video_iterator(
                    inference_session=session,
                    start_frame_idx=grasp_local_idx,
                    reverse=reverse,
                ):
                    fi = int(getattr(out, "frame_idx", -1))
                    if not (0 <= fi < n):
                        continue
                    # Occlusion / absence gate: SAM 2 emits an object-presence logit.
                    # (attribute name varies across transformers versions — treat absence
                    # as "no gate" rather than crashing)
                    score = getattr(out, "object_score_logits", None)
                    if score is not None:
                        try:
                            if float(score.reshape(-1)[0]) < self.min_score_logit:
                                continue
                        except Exception:
                            pass
                    pp = self._processor.post_process_masks(
                        [out.pred_masks],
                        original_sizes=[[h_img, w_img]],
                        binarize=True,
                    )[0]
                    m_native = np.asarray(pp[0, 0].detach().cpu()).astype(bool)  # (H, W)
                    if not m_native.any():
                        continue
                    m_out = _resize_mask(m_native, out_hw)
                    if not m_out.any():
                        continue
                    masks[fi] = m_out
                    hits[fi] = True
            del session
            torch.cuda.empty_cache()

        return masks, hits


def _resize_mask(mask_native: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize a boolean mask to ``target_hw``."""
    import cv2

    h_out, w_out = target_hw
    if mask_native.shape[-2:] == (h_out, w_out):
        return mask_native.astype(bool)
    return (
        cv2.resize(
            mask_native.astype(np.uint8),
            (w_out, h_out),
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )


# ---------------------------------------------------------------------------
# Heatmap rendering (identical to the SAM 3 pipeline)
# ---------------------------------------------------------------------------


def encode_heatmap(g: np.ndarray, out_dtype: str) -> np.ndarray:
    if out_dtype == "uint8":
        return np.clip(g * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if out_dtype == "float32":
        return g.astype(np.float32)
    raise ValueError(f"Unsupported dtype: {out_dtype}")


def render_soft_heatmaps(
    masks: np.ndarray,           # (T, H_out, W_out) bool
    visibility: np.ndarray,      # (T,) in [0, 1]
    sigma: float,                # boundary transition width (output-res pixels)
    out_dtype: str,
) -> np.ndarray:
    """Mask-based soft heatmap via signed distance + sigmoid.

    ``signed = dist_inside - dist_outside`` pushed through ``sigmoid(signed / sigma)``
    gives ~1 deep inside the mask, 0.5 on the boundary, →0 outside, with a transition
    width set by ``sigma`` (output-res pixels). Scaled by per-frame ``visibility``.
    """
    from scipy.ndimage import distance_transform_edt

    t, h_out, w_out = masks.shape
    stack = np.empty((t, h_out, w_out), dtype=np.uint8 if out_dtype == "uint8" else np.float32)
    sigma = float(max(sigma, 1e-3))
    for i in range(t):
        v = float(visibility[i])
        if v <= 0 or not masks[i].any():
            stack[i] = 0
            continue
        m = masks[i]
        dist_in = distance_transform_edt(m)
        dist_out = distance_transform_edt(~m)
        signed = dist_in - dist_out
        soft = 1.0 / (1.0 + np.exp(-signed / sigma))
        soft = (soft * v).astype(np.float32)
        stack[i] = encode_heatmap(soft, out_dtype)
    return stack


# ---------------------------------------------------------------------------
# Per-episode orchestration
# ---------------------------------------------------------------------------


def _release_bounded_territories(
    intervals: list["GraspInterval"], total: int
) -> list[tuple[int, int]]:
    """Interval i owns ``[release_{i-1}, release_i)`` (release_{-1} = 0).

    The RELEASE moment is the semantic boundary: opening the gripper ends the sub-task
    of the object it was holding, so its mask must stop there and the preceding frames
    (approach + carry) all belong to it. Frames past the last release get NO territory
    (zero heatmap). Anchors (peak frames) always lie inside their own territory because
    close_i >= release_{i-1} by the event-pairing construction.
    """
    bounds: list[tuple[int, int]] = []
    prev_release = 0
    for iv in intervals:
        end = min(int(iv.interval_end), total)
        bounds.append((prev_release, end))
        prev_release = end
    return bounds


def _territory_bounds(anchors: list[int], total: int) -> list[tuple[int, int]]:
    """Split [0, total) among grasp anchors by midpoints between adjacent anchors.

    Interval i owns [bounds[i], bounds[i+1]); its grasp anchor lies inside it. This
    keeps multi-grasp episodes from overwriting each other and bounds the SAM 2
    session to each grasp's own temporal window.
    """
    if not anchors:
        return []
    cuts = [0]
    for i in range(len(anchors) - 1):
        cuts.append((anchors[i] + anchors[i + 1]) // 2)
    cuts.append(total)
    return [(cuts[i], cuts[i + 1]) for i in range(len(anchors))]


def process_episode(
    args: argparse.Namespace,
    root: Path,
    info: dict,
    ep_row: pd.Series,
    cam_key: str,
    tracker: SAM2PointTracker,
) -> tuple[np.ndarray, list[GraspInterval]]:
    """Build the full-episode (T, H_out, W_out) heatmap stack and return it + intervals."""
    image_hw = _camera_image_size(info, cam_key)
    h, w = image_hw

    state = _load_episode_state(root, ep_row)
    closedness = gripper_closedness(
        state,
        col=args.gripper_col,
        high_is_closed=args.high_is_closed,
        smoothing=args.gripper_smoothing,
    )
    raw_intervals = detect_grasp_intervals(closedness, threshold=args.gripper_threshold)
    intervals: list[GraspInterval] = [
        GraspInterval(interval_start=c, peak=pk, interval_end=r) for c, r, pk in raw_intervals
    ]

    T = state.shape[0]
    out_hw = (int(args.heatmap_size[0]), int(args.heatmap_size[1]))
    h_out, w_out = out_hw
    masks = np.zeros((T, h_out, w_out), dtype=bool)
    visibility = np.zeros(T, dtype=np.float32)
    sigma_px = float(args.sigma_frac) * float(min(out_hw))

    if not intervals:
        return render_soft_heatmaps(masks, visibility, sigma_px, args.dtype), intervals

    # Load all frames once; clamp to the shorter of (state length, decoded frames).
    frames = load_camera_frames(root, info, cam_key, ep_row)
    n_frames = len(frames)
    if n_frames < T:
        T = n_frames
        masks = masks[:T]
        visibility = visibility[:T]

    # Which frame within each interval to click on.
    def _anchor_of(iv: GraspInterval) -> int:
        choice = str(getattr(args, "grasp_frame", "peak"))
        if choice == "release":
            a = iv.interval_end - 1
        elif choice == "close":
            a = iv.interval_start
        else:  # "peak" — gripper fully closed, object clamped & most visible
            a = iv.peak
        return int(max(0, min(a, T - 1)))

    anchors = [_anchor_of(iv) for iv in intervals]
    if str(getattr(args, "territory", "release")) == "release":
        territories = _release_bounded_territories(intervals, T)
        # A clamped anchor (rare: T shrank to the decoded frame count) must stay inside
        # its territory or the click lands in another grasp's window.
        anchors = [min(max(a, b0), b1 - 1) for a, (b0, b1) in zip(anchors, territories)]
    else:
        territories = _territory_bounds(anchors, T)

    cx, cy = args.point_xy_frac[0] * (w - 1), args.point_xy_frac[1] * (h - 1)
    # Positive-point cluster: a single click can latch onto one stud of the block, so add a
    # plus-pattern of points spanning ~cluster_frac of the image around the centre → SAM 2
    # segments the whole block. cluster_frac == 0 falls back to the single centre point.
    rx, ry = args.point_cluster_frac * (w - 1), args.point_cluster_frac * (h - 1)
    if args.point_cluster_frac > 0:
        points_xy = [(cx, cy), (cx - rx, cy), (cx + rx, cy), (cx, cy - ry), (cx, cy + ry)]
    else:
        points_xy = [(cx, cy)]
    point_xy = (cx, cy)

    stride = max(int(getattr(args, "track_stride", 1)), 1)
    for idx, (iv, grasp_abs, (b0, b1)) in enumerate(zip(intervals, anchors, territories, strict=True)):
        if b1 <= b0:
            continue
        grasp_local = grasp_abs - b0
        print(
            f"  interval {idx+1}/{len(intervals)}: territory [{b0}, {b1}) "
            f"grasp={args.grasp_frame}({grasp_abs})  close={iv.interval_start} "
            f"peak={iv.peak} release={iv.interval_end}  point=({point_xy[0]:.0f},{point_xy[1]:.0f})",
            flush=True,
        )
        # Temporal stride: SAM 2 keeps the WHOLE session's processed frames in memory
        # (~model-res tensors × territory length — a 2,400-frame territory OOM-kills a
        # 60GB host). Tracking every Nth frame divides that by N; skipped frames reuse
        # the nearest tracked mask (GT is a soft blob — sub-N-frame motion is below its
        # resolution). The click anchor is kept ON the strided grid exactly.
        n_terr = b1 - b0
        sel = np.arange(grasp_local % stride, n_terr, stride, dtype=int)
        if len(sel) == 0:
            sel = np.array([grasp_local], dtype=int)
        anchor_pos = int(np.where(sel == grasp_local)[0][0]) if grasp_local in sel else int(
            np.argmin(np.abs(sel - grasp_local)))
        m_sel, _hits = tracker.track_from_point(
            frames[b0:b1][sel],
            grasp_local_idx=anchor_pos,
            points_xy=points_xy,
            image_hw=image_hw,
            out_hw=out_hw,
        )
        # A click that misses the object (e.g. a thin handle) latches onto the background
        # (table, cabinet face) and covers most of the image: drop such an interval (its
        # frames stay all-zero → masked out with --heatmap-skip-zero-frames).
        anchor_area = float(m_sel[anchor_pos].mean())
        if anchor_area > float(args.max_anchor_area_frac):
            print(f"    dropped: anchor mask covers {anchor_area:.0%} of the image", flush=True)
            continue
        # Nearest-tracked-frame fill back to full rate.
        nearest = np.clip(np.round((np.arange(n_terr) - sel[0]) / stride).astype(int), 0, len(sel) - 1)
        masks[b0:b1] = m_sel[nearest]
        visibility[b0:b1] = 1.0  # render zeroes frames whose mask is empty

    stack = render_soft_heatmaps(masks, visibility, sigma_px, args.dtype)
    return stack, intervals


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--cameras", nargs="+", required=True)
    p.add_argument("--out", type=Path, default=None, help="default: {root}/heatmaps_intervals")
    p.add_argument("--episodes", nargs="+", type=int, default=None)
    # Gripper segmentation
    p.add_argument(
        "--gripper-col",
        type=int,
        default=15,
        help="Column of the wrist gripper joint in observation.state (right=15, left=7).",
    )
    p.add_argument("--high-is-closed", action="store_true")
    p.add_argument("--gripper-smoothing", type=int, default=5)
    p.add_argument("--gripper-threshold", type=float, default=0.5)
    p.add_argument(
        "--track-stride",
        type=int,
        default=1,
        help="Track every Nth frame in each territory and reuse the nearest tracked mask "
        "for skipped frames. SAM 2 holds the whole session in RAM, so long territories "
        "(2k+ frames) OOM without this. 3 is a safe default for 30Hz data.",
    )
    p.add_argument(
        "--territory",
        choices=["release", "midpoint"],
        default="release",
        help="Temporal ownership of each grasp interval. 'release' (default): "
        "[prev_release, this_release) — the mask stops the moment the gripper opens "
        "(multi-task consistent; frames after the last release stay unmasked). "
        "'midpoint': legacy split at midpoints between grasp anchors.",
    )
    p.add_argument(
        "--grasp-frame",
        choices=["peak", "close", "release"],
        default="peak",
        help="Frame within each grasp interval to click on. peak: gripper fully closed "
        "(object clamped & most visible; default). close: just-closed. release: opening.",
    )
    # Point prompt: where the grasped object appears in the wrist view at the grasp frame.
    p.add_argument(
        "--point-xy-frac",
        nargs=2,
        type=float,
        default=[0.5, 0.85],
        metavar=("X", "Y"),
        help="Positive-click location as a fraction of image (W, H). Bottom-centre "
        "(0.5, 0.85) is where the gripped block sits in the wrist cam.",
    )
    p.add_argument(
        "--point-cluster-frac",
        type=float,
        default=0.0,
        help="Radius (fraction of image W/H) of a 5-point positive cluster (plus pattern) "
        "around --point-xy-frac. >0 makes SAM 2 segment the WHOLE block instead of a single "
        "stud under one point. 0 (default) = single point.",
    )
    # SAM 2
    p.add_argument("--sam2-model", default="facebook/sam2.1-hiera-large")
    p.add_argument("--sam2-device", default="cuda")
    p.add_argument("--sam2-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument(
        "--sam2-min-score-logit",
        type=float,
        default=0.0,
        help="Object-presence gate: frames whose SAM 2 object_score_logit falls below "
        "this are treated as misses (no mask). 0.0 ≈ 'present'.",
    )
    p.add_argument("--sam2-token", default=None)
    p.add_argument(
        "--max-anchor-area-frac",
        type=float,
        default=1.0,
        help="Drop a grasp interval whose mask at the click frame covers more than this "
        "fraction of the image (the click hit the background). 1.0 (default) = keep all.",
    )
    # Heatmap rendering
    p.add_argument(
        "--sigma-frac",
        type=float,
        default=0.06,
        help="Boundary transition width of the signed-distance sigmoid as a fraction of "
        "the shorter heatmap side (output-res pixels). Default 0.06 ≈ 3.6px at 60x106.",
    )
    p.add_argument("--heatmap-size", nargs=2, type=int, default=[60, 106], metavar=("H", "W"))
    p.add_argument("--dtype", choices=["uint8", "float32"], default="uint8")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--intervals-out",
        type=Path,
        default=None,
        help="Optional: dump detected intervals (per ep/cam) to this JSON file.",
    )
    args = p.parse_args()

    root: Path = args.root
    info = _load_info(root)
    episodes_df = _load_episodes_meta(root)

    out_root = args.out if args.out is not None else root / "heatmaps_intervals"
    out_root.mkdir(parents=True, exist_ok=True)

    if args.episodes is None:
        rows = episodes_df.sort_values("episode_index").to_dict("records")
    else:
        wanted = {int(e) for e in args.episodes}
        rows = (
            episodes_df[episodes_df.episode_index.isin(wanted)]
            .sort_values("episode_index")
            .to_dict("records")
        )

    tracker = SAM2PointTracker(
        model_id=args.sam2_model,
        device=args.sam2_device,
        dtype=args.sam2_dtype,
        hf_token=args.sam2_token,
        min_score_logit=args.sam2_min_score_logit,
    )

    print(f"[hsg-sam2] {len(rows)} episodes × {len(args.cameras)} cameras → {out_root}")
    print(
        f"[hsg-sam2] gripper_col={args.gripper_col} threshold={args.gripper_threshold} "
        f"grasp_frame={args.grasp_frame} point_xy_frac={args.point_xy_frac} "
        f"model={args.sam2_model}"
    )

    intervals_log: dict[str, dict] = {}

    for ep_row_dict in rows:
        ep_row = pd.Series(ep_row_dict)
        ep_idx = int(ep_row["episode_index"])
        for cam_key in args.cameras:
            out_dir = out_root / cam_key
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"episode_{ep_idx:06d}.npy"
            if out_path.exists() and not args.overwrite:
                print(f"[hsg-sam2] ep {ep_idx} cam {cam_key}: exists, skipping")
                continue

            print(f"[hsg-sam2] ep {ep_idx} cam {cam_key}: detecting intervals + tracking")
            try:
                stack, intervals = process_episode(
                    args=args, root=root, info=info, ep_row=ep_row, cam_key=cam_key, tracker=tracker,
                )
            except Exception as e:
                print(
                    f"[hsg-sam2] ep {ep_idx} cam {cam_key}: FAILED ({type(e).__name__}: {e})",
                    file=sys.stderr,
                )
                continue

            tmp_path = out_path.with_name(out_path.name + ".tmp.npy")
            np.save(tmp_path, stack)
            tmp_path.replace(out_path)
            mb = out_path.stat().st_size / 1e6
            print(
                f"[hsg-sam2] ep {ep_idx:4d} cam {cam_key}: {stack.shape} {stack.dtype} "
                f"({mb:.1f} MB) intervals={len(intervals)}"
            )

            if args.intervals_out is not None:
                intervals_log.setdefault(f"ep_{ep_idx:06d}", {})[cam_key] = [
                    {
                        "interval_start": iv.interval_start,
                        "peak": iv.peak,
                        "interval_end": iv.interval_end,
                    }
                    for iv in intervals
                ]

    if args.intervals_out is not None:
        args.intervals_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.intervals_out, "w") as f:
            json.dump(intervals_log, f, indent=2)
        print(f"[hsg-sam2] intervals dumped to {args.intervals_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
