#!/usr/bin/env python
"""Downsample a lerobot v3.0 dataset by keeping every Nth frame per episode (stride).

Motion-speedup experiment: the kept frames are written back at the ORIGINAL fps, so a
stride-2 dataset contains trajectories whose per-step displacement is 2x — a policy
trained on it and executed at the same control rate moves ~2x faster than the demos.

Values (state/action) are copied unchanged; camera frames are decoded from the source
videos and re-encoded (lossy but same codec family as recording). Stats are recomputed
by the writer, so delta/per-horizon stats derived at train time see the 2x steps.

Usage:
    python scripts/downsample_dataset.py \
        --src dataset/<dataset> --dst dataset/<dataset>_ds2

Smoke test: add --max-episodes 2 and a throwaway --dst, then --verify-only both roots.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import DEFAULT_FEATURES


def _frame_value(feat: dict, value):
    """Convert a __getitem__ value into what add_frame/validate_frame expects."""
    if feat["dtype"] in ("video", "image"):
        # decoded video frame: CHW float [0,1] torch → HWC uint8 np
        return (value.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
    if isinstance(value, torch.Tensor):
        return value.numpy()
    return value


def _episode_lengths(src: LeRobotDataset) -> list[tuple[int, int, list[str]]]:
    """[(episode_index, length, tasks)] in episode order; sanity-checked against len(src)."""
    eps = src.meta.episodes
    rows = sorted(
        (int(e), int(l), list(t) if not isinstance(t, str) else [t])
        for e, l, t in zip(eps["episode_index"], eps["length"], eps["tasks"], strict=True)
    )
    assert sum(l for _, l, _ in rows) == len(src), "episode lengths != dataset length"
    return rows


def convert(src_root: Path, dst_root: Path, stride: int, offset: int, max_episodes: int | None):
    src = LeRobotDataset(f"local/{src_root.name}", root=src_root)
    features = {k: dict(v) for k, v in src.meta.info["features"].items() if k not in DEFAULT_FEATURES}
    print(f"[ds] src: {src.meta.total_episodes} episodes, {len(src)} frames, fps={src.fps}")
    print(f"[ds] stride={stride} offset={offset} → dst fps stays {src.fps} (trajectory {stride}x faster)")

    dst = LeRobotDataset.create(
        repo_id=f"local/{dst_root.name}",
        fps=src.fps,  # same declared fps + strided frames = stride-x faster motion
        features=features,
        root=dst_root,
        robot_type=src.meta.robot_type,
        use_videos=True,
        image_writer_threads=12,
    )

    rows = _episode_lengths(src)
    if max_episodes is not None:
        rows = rows[:max_episodes]
    t0 = time.time()
    start = 0
    # global start index per episode = cumsum of lengths in episode order
    starts = {}
    for e, l, _ in _episode_lengths(src):
        starts[e] = start
        start += l

    for n_done, (ep, length, tasks) in enumerate(rows):
        task_fallback = tasks[0] if tasks else ""
        for j in range(offset, length, stride):
            item = src[starts[ep] + j]
            frame = {k: _frame_value(features[k], item[k]) for k in features}
            frame["task"] = item.get("task") or task_fallback
            dst.add_frame(frame)
        dst.save_episode()
        if (n_done + 1) % 50 == 0 or n_done + 1 == len(rows):
            rate = (n_done + 1) / max(time.time() - t0, 1e-6)
            eta_min = (len(rows) - n_done - 1) / max(rate, 1e-9) / 60
            print(f"[ds] {n_done + 1}/{len(rows)} episodes ({rate:.2f} ep/s, ETA {eta_min:.0f} min)", flush=True)

    print(f"[ds] wrote {dst.meta.total_episodes} episodes, {dst.meta.total_frames} frames -> {dst_root}")


def verify(src_root: Path, dst_root: Path, stride: int, offset: int, n_check: int = 5):
    src = LeRobotDataset(f"local/{src_root.name}", root=src_root)
    dst = LeRobotDataset(f"local/{dst_root.name}", root=dst_root)
    s_rows, d_rows = _episode_lengths(src), _episode_lengths(dst)
    assert len(d_rows) <= len(s_rows)
    ok = True
    # per-episode length check
    for (se, sl, _), (de, dl, _) in zip(s_rows, d_rows, strict=False):
        expect = len(range(offset, sl, stride))
        if dl != expect:
            print(f"[verify] FAIL ep {se}: dst length {dl} != expected {expect}")
            ok = False
    # value + image spot checks on the first n_check episodes
    s_start = d_start = 0
    for (se, sl, _), (de, dl, _) in list(zip(s_rows, d_rows, strict=False))[:n_check]:
        for j in (0, dl // 2, dl - 1):
            s_item = src[s_start + offset + j * stride]
            d_item = dst[d_start + j]
            for key in ("observation.state", "action"):
                if not torch.allclose(s_item[key], d_item[key], atol=1e-6):
                    print(f"[verify] FAIL ep {se} frame {j}: {key} mismatch")
                    ok = False
            img_key = "observation.images.cam_head"
            diff = (s_item[img_key] - d_item[img_key]).abs().mean().item()
            if diff > 0.05:  # re-encode is lossy; catch gross misalignment only
                print(f"[verify] FAIL ep {se} frame {j}: image diff {diff:.4f} > 0.05")
                ok = False
        s_start += sl
        d_start += dl
    print("[verify] PASSED" if ok else "[verify] FAILED")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-episodes", type=int, default=None, help="Smoke test: convert only the first N episodes.")
    ap.add_argument("--verify-only", action="store_true", help="Skip conversion; verify an existing dst against src.")
    ap.add_argument("--force", action="store_true", help="Remove an existing dst before converting.")
    args = ap.parse_args()

    if not args.verify_only:
        if args.dst.exists():
            if not args.force:
                raise SystemExit(f"dst exists: {args.dst} (pass --force to overwrite)")
            shutil.rmtree(args.dst)
        convert(args.src, args.dst, args.stride, args.offset, args.max_episodes)
    return 0 if verify(args.src, args.dst, args.stride, args.offset) else 1


if __name__ == "__main__":
    raise SystemExit(main())
