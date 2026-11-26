"""Measure the per-call inference latency of HSG checkpoints (batch 1, as on the robot).

Times ``preprocessor + predict_action_chunk`` on random camera images and state, with the
language command a fixed string (cached by the frozen encoder after the first call, as in a
deployed episode). Reports the median and p90 over ``--iters`` calls after ``--warmup``.

Usage:
    python scripts/policy_latency.py --ckpt runs/a/step_0030000 runs/b/step_0030000 \\
        --task "put the bowl on the plate" --out latency.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def measure(ckpt: str, task: str, iters: int, warmup: int, device) -> dict:
    import torch
    from lerobot.processor import PolicyProcessorPipeline
    from lerobot.utils.constants import POLICY_PREPROCESSOR_DEFAULT_NAME

    from hsg import HSGPolicy

    policy = HSGPolicy.from_pretrained(ckpt).to(device).eval()
    pre = PolicyProcessorPipeline.from_pretrained(ckpt, config_filename=f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json")
    cfg = policy.config
    rng = np.random.default_rng(0)
    state_dim = int(cfg.input_features["observation.state"].shape[0])

    def make_batch() -> dict:
        batch = {"observation.state": torch.from_numpy(rng.standard_normal((1, state_dim)).astype(np.float32))}
        for k in cfg.image_features:
            c, h, w = cfg.image_features[k].shape
            batch[k] = torch.from_numpy(rng.random((1, c, h, w), dtype=np.float32))
        if getattr(cfg, "language_encoder_id", ""):
            batch["task"] = [task]
        return batch

    times = []
    for i in range(warmup + iters):
        batch = make_batch()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        b = pre(batch)
        b = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
        with torch.inference_mode():
            policy.predict_action_chunk(b)
        torch.cuda.synchronize(device)
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1e3)
    t = np.asarray(times)
    return {
        "ckpt": ckpt,
        "params_total_M": round(sum(p.numel() for p in policy.parameters()) / 1e6, 2),
        "median_ms": round(float(np.median(t)), 2),
        "p90_ms": round(float(np.percentile(t, 90)), 2),
        "iters": iters,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--task", default="put the bowl on the plate")
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    sys.path.insert(0, str(REPO))
    import torch

    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name(device)
    results = []
    for ck in args.ckpt:
        r = measure(ck, args.task, args.iters, args.warmup, device)
        r["gpu"] = gpu
        print(f"[latency] {ck}: median {r['median_ms']} ms, p90 {r['p90_ms']} ms ({r['params_total_M']}M params, {gpu})", flush=True)
        results.append(r)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
