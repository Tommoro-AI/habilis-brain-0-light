#!/usr/bin/env python
"""Visual check for heatmap GT quality + merge remapping correctness.

For each SOURCE block of a merged dataset (episode ranges from the merge order), sample
the first/middle/last episode that has a heatmap file, overlay the heatmap onto the
camera frame at t = 25/50/75% of the episode, and write one annotated grid JPEG per
source. A wrong remap offset shows up immediately: the blob will not sit on the
target object the camera actually sees (frames and heatmaps would come from different
episodes). Also prints per-source stats (files, peak intensity, all-zero frame share).

Run on the machine holding the dataset (CPU only):
  python scripts/viz_heatmap_check.py \
      --root <merged_root> --heatmap-root <merged_root>/<heatmap_dirname> \
      --sources <source1>:<n_episodes> <source2>:<n_episodes> ... --out /tmp/hm_viz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CAM = "observation.images.cam_wrist_right"


def load_frame(ds, global_idx: int) -> np.ndarray:
    item = ds[global_idx]
    img = item[CAM]  # (3, H, W) float [0,1]
    return (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def overlay(frame: np.ndarray, hm: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    hm_f = hm.astype(np.float32)
    hm_f = hm_f / 255.0 if hm.dtype == np.uint8 else hm_f
    hm_up = cv2.resize(hm_f, (w, h), interpolation=cv2.INTER_LINEAR)
    color = np.zeros_like(frame)
    color[..., 0] = 255  # red (RGB)
    alpha = (hm_up * 0.65)[..., None]
    out = frame.astype(np.float32) * (1 - alpha) + color.astype(np.float32) * alpha
    return out.astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--heatmap-root", type=Path, required=True)
    ap.add_argument("--sources", nargs="+", required=True,
                    help="name:episode_count in MERGE order (offsets derived cumulatively)")
    ap.add_argument("--out", type=Path, default=Path("/tmp/hm_viz"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(f"local/{args.root.name}", root=args.root)
    ep_df = pd.concat(
        [pd.read_parquet(f) for f in sorted((args.root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))],
        ignore_index=True,
    )
    lengths = dict(zip(ep_df["episode_index"].astype(int), ep_df["length"].astype(int)))
    tasks = {}
    for e, t in zip(ep_df["episode_index"], ep_df["tasks"]):
        tl = [t] if isinstance(t, str) else list(t)
        tasks[int(e)] = str(tl[0]) if tl else "?"
    starts = {}
    acc = 0
    for e in sorted(lengths):
        starts[e] = acc
        acc += lengths[e]

    hm_dir = args.heatmap_root / CAM
    offset = 0
    print(f"{'source':26s} {'range':>13s} {'files':>5s} {'zero-frames':>11s} {'mean-peak':>9s}")
    for spec in args.sources:
        name, n = spec.rsplit(":", 1)
        n = int(n)
        block = list(range(offset, offset + n))
        with_hm = [e for e in block if (hm_dir / f"episode_{e:06d}.npy").exists()]
        # stats over a sample of this block's heatmaps
        peaks, zero_frames, tot_frames = [], 0, 0
        for e in with_hm[:: max(1, len(with_hm) // 40)]:
            a = np.load(hm_dir / f"episode_{e:06d}.npy", mmap_mode="r")
            m = np.asarray(a).reshape(a.shape[0], -1).max(axis=1)
            peaks.append(float(m.mean()))
            zero_frames += int((m == 0).sum())
            tot_frames += len(m)
        print(f"{name:26s} {offset:>6d}-{offset + n - 1:<6d} {len(with_hm):>5d} "
              f"{zero_frames / max(tot_frames, 1):>10.1%} {np.mean(peaks):>9.1f}")

        picks = [with_hm[0], with_hm[len(with_hm) // 2], with_hm[-1]] if with_hm else []
        tiles = []
        for e in picks:
            T = lengths[e]
            hm_ep = np.load(hm_dir / f"episode_{e:06d}.npy", mmap_mode="r")
            assert hm_ep.shape[0] == T, f"ep {e}: heatmap {hm_ep.shape[0]} != length {T}"
            row = []
            for frac in (0.25, 0.5, 0.75):
                t = min(int(T * frac), T - 1)
                tile = np.ascontiguousarray(
                    overlay(load_frame(ds, starts[e] + t), np.asarray(hm_ep[t]))
                )
                cv2.putText(tile, f"ep{e} t{t}/{T}", (6, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
                row.append(tile)
            strip = np.concatenate(row, axis=1)
            label = np.full((26, strip.shape[1], 3), 30, dtype=np.uint8)
            cv2.putText(label, f"{name}  ep{e}: {tasks.get(e, '?')[:70]}", (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1)
            tiles.append(np.concatenate([label, strip], axis=0))
        if tiles:
            grid = np.concatenate(tiles, axis=0)
            out = args.out / f"hm_check_{name}.jpg"
            cv2.imwrite(str(out), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
            print(f"  -> {out}")
        offset += n
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
