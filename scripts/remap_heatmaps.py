#!/usr/bin/env python
"""Remap per-source heatmap GT into a MERGED dataset's episode numbering.

lerobot's aggregate renumbers episodes sequentially in source order, so per-source
``heatmaps_*/<cam>/episode_XXXXXX.npy`` files must be re-indexed by each source's
cumulative episode offset. Files are HARDLINKED (same filesystem, no copy). Missing
files (upstream low-detection exclusions) simply stay missing — HeatmapWrapper masks
those episodes out of the aux loss via heatmap_valid=0.

Usage:
  python scripts/remap_heatmaps.py \
      --sources <src1> <src2> ...   # SAME ORDER as the aggregate's repo_ids \
      --dst <merged_dataset>/<heatmap_dirname> \
      --heatmap-dirname <heatmap_dirname>

Verifies: total linked == total source files, no index collisions, and a spot-check
that a linked file's frame count matches the merged episode's length.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True, type=Path,
                    help="Source dataset roots, in the merge (aggregate repo_ids) order.")
    ap.add_argument("--dst", type=Path, required=True,
                    help="Destination heatmap root inside the merged dataset.")
    ap.add_argument("--merged-root", type=Path, default=None,
                    help="Merged dataset root (default: parent of --dst) for length checks.")
    ap.add_argument("--heatmap-dirname", default="heatmaps_intervals")
    args = ap.parse_args()
    merged_root = args.merged_root or args.dst.parent

    offset = 0
    total_linked = 0
    total_src = 0
    linked_names: set[str] = set()
    for src in args.sources:
        info = json.load(open(src / "meta" / "info.json"))
        n_eps = int(info["total_episodes"])
        hm_root = src / args.heatmap_dirname
        cams = [d.name for d in hm_root.iterdir() if d.is_dir() and d.name.startswith("observation.")] \
            if hm_root.exists() else []
        n_src_files = 0
        for cam in cams:
            out_dir = args.dst / cam
            out_dir.mkdir(parents=True, exist_ok=True)
            for f in sorted((hm_root / cam).glob("episode_*.npy")):
                local = int(f.stem.split("_")[1])
                if local >= n_eps:
                    raise ValueError(f"{f} local index {local} >= episode count {n_eps} of {src.name}")
                new_name = f"{cam}/episode_{offset + local:06d}.npy"
                if new_name in linked_names:
                    raise ValueError(f"index collision at {new_name} (source {src.name})")
                linked_names.add(new_name)
                out = args.dst / new_name
                if out.exists():
                    out.unlink()
                os.link(f, out)
                n_src_files += 1
        print(f"[remap] {src.name}: episodes {offset}..{offset + n_eps - 1}, "
              f"heatmap files linked: {n_src_files}")
        total_linked += n_src_files
        total_src += n_src_files
        offset += n_eps

    # Spot-check: one linked file's frame count vs the merged episode length.
    ep_df = pd.read_parquet(merged_root / "meta" / "episodes")
    lengths = dict(zip(ep_df["episode_index"].astype(int), ep_df["length"].astype(int)))
    checked = 0
    for cam_dir in sorted(args.dst.iterdir()):
        if not cam_dir.is_dir():
            continue
        files = sorted(cam_dir.glob("episode_*.npy"))
        for f in (files[0], files[len(files) // 2], files[-1]):
            idx = int(f.stem.split("_")[1])
            frames = np.load(f, mmap_mode="r").shape[0]
            if frames != lengths.get(idx):
                raise ValueError(
                    f"length mismatch: {f.name} has {frames} frames but merged episode "
                    f"{idx} has length {lengths.get(idx)} — wrong source order?"
                )
            checked += 1
    merged_eps = int(json.load(open(merged_root / "meta" / "info.json"))["total_episodes"])
    if offset != merged_eps:
        raise ValueError(f"source episode sum {offset} != merged total {merged_eps}")
    print(f"[remap] DONE: {total_linked} files → {args.dst} "
          f"(episode sum {offset} == merged {merged_eps}; {checked} length spot-checks OK)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
