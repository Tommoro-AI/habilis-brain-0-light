"""Quick visual sanity-check for generated heatmap GT (SAM 2 / SAM 3 pipelines).

Samples frames across an episode and renders a montage:
  row 1: original wrist-cam frame
  row 2: heatmap-only (colormap selectable via --colormap; 'red' for paper figures)
  row 3: heatmap overlaid on the frame

Grasp-interval context (close / peak / release from the gripper signal) is annotated
so you can tell whether the heatmap lands on the right object during the grasp and
fades where it should. Uses only OpenCV + numpy (no matplotlib).

Usage:
    python scripts/viz_heatmap_preview.py \
        --root dataset/<dataset> \
        --cam observation.images.cam_wrist_left \
        --episode 0 \
        --out /tmp/ep0_left_preview.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import make_heatmaps_sam2 as mh


def _label_bar(width: int, text: str, height: int = 22) -> np.ndarray:
    import cv2

    bar = np.full((height, width, 3), 30, dtype=np.uint8)
    cv2.putText(bar, text, (6, height - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    return bar


def main() -> int:
    import cv2

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--cam", default="observation.images.cam_wrist_left")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--heatmap-root", type=Path, default=None, help="default: {root}/heatmaps_intervals")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--num-frames", type=int, default=8)
    p.add_argument("--gripper-col", type=int, default=7)
    p.add_argument("--high-is-closed", action="store_true")
    p.add_argument("--gripper-smoothing", type=int, default=5)
    p.add_argument("--gripper-threshold", type=float, default=0.5)
    p.add_argument("--alpha", type=float, default=0.6, help="Max overlay opacity of the heatmap.")
    p.add_argument(
        "--no-labels",
        action="store_true",
        help="Omit the header and per-column label bars — pure image grid (paper figures).",
    )
    p.add_argument(
        "--no-interval-frames",
        action="store_true",
        help="Do NOT force-include close/peak/release frames; use exactly --num-frames "
        "evenly spaced columns.",
    )
    p.add_argument(
        "--colormap",
        choices=["viridis", "red", "hot"],
        default="viridis",
        help="Heatmap colouring. 'red': black->red->white ramp (paper-friendly heat look); "
        "'hot': OpenCV COLORMAP_HOT; 'viridis': legacy.",
    )
    p.add_argument(
        "--point-xy-frac", nargs=2, type=float, default=None, metavar=("X", "Y"),
        help="If set, draw the SAM2 click point (as a fraction of W,H) as a red dot on row 1.",
    )
    args = p.parse_args()

    root: Path = args.root
    info = mh._load_info(root)
    fps = float(info["fps"])
    epdf = mh._load_episodes_meta(root)
    sel = epdf[epdf.episode_index == args.episode]
    if len(sel) == 0:
        raise SystemExit(f"episode {args.episode} not found under {root}")
    ep_row = pd.Series(sel.iloc[0])

    hm_root = args.heatmap_root if args.heatmap_root is not None else root / "heatmaps_intervals"
    hm_path = hm_root / args.cam / f"episode_{args.episode:06d}.npy"
    if not hm_path.exists():
        raise SystemExit(f"heatmap not found: {hm_path}")
    heatmap = np.load(hm_path)  # (T, h, w) uint8
    if heatmap.dtype != np.uint8:
        heatmap = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8) if heatmap.max() <= 1.0 else heatmap.astype(np.uint8)

    video_path, from_ts, to_ts = mh._episode_video_path(root, args.cam, ep_row)
    frames = mh._load_episode_frames(video_path, from_ts, to_ts, fps)  # (N, H, W, 3) RGB

    T = min(len(heatmap), len(frames))
    if T == 0:
        raise SystemExit("no overlapping frames between heatmap and video")
    H, W = frames.shape[1], frames.shape[2]

    # Grasp interval context for annotation.
    state = mh._load_episode_state(root, ep_row)
    cl = mh.gripper_closedness(state, col=args.gripper_col, high_is_closed=args.high_is_closed,
                               smoothing=args.gripper_smoothing)
    intervals = mh.detect_grasp_intervals(cl, threshold=args.gripper_threshold)

    def _phase(t: int) -> str:
        for c, r, pk in intervals:
            if c <= t < r:
                return "PEAK" if t == pk else "GRASP"
        return ""

    # Evenly sampled frames across the episode, plus each interval's close/peak/release.
    n = max(2, int(args.num_frames))
    idxs = set(np.linspace(0, T - 1, n).round().astype(int).tolist())
    if not args.no_interval_frames:
        for c, r, pk in intervals:
            for f in (c, pk, min(r, T - 1)):
                if 0 <= f < T:
                    idxs.add(int(f))
    idxs = sorted(idxs)

    click = None
    if args.point_xy_frac is not None:
        click = (int(args.point_xy_frac[0] * (W - 1)), int(args.point_xy_frac[1] * (H - 1)))

    orig_cells, hm_cells, ov_cells, lbls = [], [], [], []
    for t in idxs:
        frame_bgr = cv2.cvtColor(frames[t], cv2.COLOR_RGB2BGR)
        if click is not None:
            cv2.circle(frame_bgr, click, 7, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.drawMarker(frame_bgr, click, (0, 0, 255), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
        hm = cv2.resize(heatmap[t], (W, H), interpolation=cv2.INTER_LINEAR)
        if args.colormap == "viridis":
            hm_color = cv2.applyColorMap(hm, cv2.COLORMAP_VIRIDIS)
        elif args.colormap == "hot":
            hm_color = cv2.applyColorMap(hm, cv2.COLORMAP_HOT)
        else:  # 'red' — smooth black -> red -> white heat ramp (BGR), gamma-lifted so
            # mid values (mask boundary ~0.5) stay clearly visible like viridis does.
            g = hm.astype(np.float32) / 255.0
            r_ch = np.clip(g ** 0.55 * 1.15, 0, 1)
            gb_ch = np.clip(g * 1.8 - 1.0, 0, 1) * 0.85
            hm_color = np.stack([gb_ch * 255, gb_ch * 255, r_ch * 255], axis=-1).astype(np.uint8)
        a = (hm.astype(np.float32) / 255.0 * float(args.alpha))[..., None]
        overlay = (frame_bgr.astype(np.float32) * (1 - a) + hm_color.astype(np.float32) * a).astype(np.uint8)
        orig_cells.append(frame_bgr)
        hm_cells.append(hm_color)
        ov_cells.append(overlay)
        ph = _phase(t)
        peak_v = float(cl[t]) if t < len(cl) else 0.0
        lbls.append(f"f{t} c={peak_v:.2f}" + (f" {ph}" if ph else ""))

    gap = 4
    sep = np.full((H, gap, 3), 60, dtype=np.uint8)

    def _row(cells: list[np.ndarray]) -> np.ndarray:
        out = []
        for i, c in enumerate(cells):
            out.append(c)
            if i < len(cells) - 1:
                out.append(sep)
        return np.hstack(out)

    row_orig, row_hm, row_ov = _row(orig_cells), _row(hm_cells), _row(ov_cells)
    row_w = row_orig.shape[1]

    # Per-column frame labels above the montage.
    lbl_bar = np.full((22, row_w, 3), 30, dtype=np.uint8)
    x = 0
    for i, txt in enumerate(lbls):
        cv2.putText(lbl_bar, txt, (x + 4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
        x += W + gap

    hgap = np.full((gap, row_w, 3), 60, dtype=np.uint8)
    parts = [] if args.no_labels else [
        _label_bar(row_w, f"{args.cam}  ep{args.episode}  (row1: frame | row2: heatmap | row3: overlay)"),
        lbl_bar,
    ]
    montage = np.vstack(parts + [
        row_orig, hgap,
        row_hm, hgap,
        row_ov,
    ])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), montage)
    print(f"[viz] wrote {args.out}  ({montage.shape[1]}x{montage.shape[0]})  "
          f"frames={idxs}  intervals={intervals}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
