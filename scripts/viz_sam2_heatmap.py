#!/usr/bin/env python
"""Overlay a generated SAM2 heatmap GT onto the episode video for eyeballing.

Renders an mp4 (and a boundary montage png) with:
  * the heatmap as a red alpha overlay,
  * a gripper-closedness bar with close/peak/release markers,
  * frame index + phase label (which grasp interval's territory the frame is in).

Usage:
  python scripts/viz_sam2_heatmap.py --root <dataset> --cam observation.images.cam_wrist_right \
      --heatmap-root <dataset>/heatmaps_sam2_release --episode 3 --out /tmp/ep3.mp4 \
      [--intervals /tmp/intervals.json] [--montage /tmp/ep3_montage.png]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_heatmaps_sam2 import (  # noqa: E402
    _load_episodes_meta,
    _load_episode_state,
    _load_info,
    load_camera_frames,
    gripper_closedness,
    detect_grasp_intervals,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--cam", required=True)
    ap.add_argument("--heatmap-root", type=Path, required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--montage", type=Path, default=None)
    ap.add_argument("--gripper-col", type=int, default=15)
    ap.add_argument("--high-is-closed", action="store_true")
    ap.add_argument("--gripper-smoothing", type=int, default=5)
    ap.add_argument("--gripper-threshold", type=float, default=0.5)
    args = ap.parse_args()

    import cv2

    info = _load_info(args.root)
    fps = float(info["fps"])
    eps = _load_episodes_meta(args.root)
    row = eps[eps.episode_index == args.episode].iloc[0]

    frames = load_camera_frames(args.root, info, args.cam, row)  # (T, H, W, 3) RGB
    hm = np.load(args.heatmap_root / args.cam / f"episode_{args.episode:06d}.npy")
    T = min(len(frames), len(hm))
    frames, hm = frames[:T], hm[:T]

    state = _load_episode_state(args.root, row)
    cls = gripper_closedness(state, args.gripper_col, args.high_is_closed, args.gripper_smoothing)[:T]
    intervals = detect_grasp_intervals(cls, args.gripper_threshold)
    releases = [r for (_c, r, _p) in intervals]
    print(f"ep {args.episode}: T={T}, intervals={[(c, p, r) for c, r, p in intervals]}")

    H, W = frames.shape[1:3]
    bar_h = 40
    vw = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H + bar_h))

    def render(i: int) -> np.ndarray:
        img = frames[i][..., ::-1].astype(np.float32)  # BGR
        g = hm[i].astype(np.float32) / 255.0
        g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
        overlay = img.copy()
        overlay[..., 2] = np.minimum(255.0, overlay[..., 2] + 180.0 * g)  # red channel
        img = (0.35 * img + 0.65 * overlay).astype(np.uint8)
        # closedness bar with markers
        bar = np.full((bar_h, W, 3), 30, dtype=np.uint8)
        xs = (np.arange(T) / max(T - 1, 1) * (W - 1)).astype(int)
        ys = bar_h - 4 - (cls * (bar_h - 8)).astype(int)
        for a, b in zip(range(T - 1), range(1, T)):
            cv2.line(bar, (xs[a], ys[a]), (xs[b], ys[b]), (200, 200, 200), 1)
        for c, r, p in intervals:
            cv2.line(bar, (xs[min(c, T - 1)], 0), (xs[min(c, T - 1)], bar_h), (0, 200, 0), 1)     # close
            cv2.line(bar, (xs[min(p, T - 1)], 0), (xs[min(p, T - 1)], bar_h), (0, 200, 255), 1)   # peak
            cv2.line(bar, (xs[min(r, T - 1) - 1], 0), (xs[min(r, T - 1) - 1], bar_h), (0, 0, 255), 2)  # release
        cv2.line(bar, (xs[i], 0), (xs[i], bar_h), (255, 255, 255), 1)
        phase = "post-last-release"
        prev_r = 0
        for k, (c, r, p) in enumerate(intervals):
            if prev_r <= i < r:
                phase = f"grasp {k + 1} territory"
                break
            prev_r = r
        cv2.putText(img, f"f{i}  {phase}  mask%={100.0 * (g > 0.2).mean():.1f}",
                    (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
        return np.vstack([img, bar])

    for i in range(T):
        vw.write(render(i))
    vw.release()
    print(f"wrote {args.out}")

    if args.montage is not None and releases:
        # 3 frames around each release boundary (r-10, r-1, r+8) — the mask must be ON
        # before the release and OFF (or the NEXT object) after it.
        cells = []
        for r in releases:
            for off in (-10, -1, 8):
                i = int(np.clip(r + off, 0, T - 1))
                cells.append(render(i))
        rows_n = len(releases)
        cell_h, cell_w = cells[0].shape[:2]
        grid = np.zeros((rows_n * cell_h, 3 * cell_w, 3), dtype=np.uint8)
        for j, cell in enumerate(cells):
            rr, cc = divmod(j, 3)
            grid[rr * cell_h:(rr + 1) * cell_h, cc * cell_w:(cc + 1) * cell_w] = cell
        cv2.imwrite(str(args.montage), grid)
        print(f"wrote {args.montage}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
