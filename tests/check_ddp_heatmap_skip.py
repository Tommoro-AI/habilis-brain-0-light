#!/usr/bin/env python
"""Regression test: DDP must survive a rank whose batch has no labelled heatmap frame.

With --heatmap-skip-zero-frames a rank can draw a batch whose heatmap_valid is all zero; the
heatmap loss then skips that camera, the heatmap head gets no gradient on that rank, and DDP
aborted with "Expected to have finished reduction in the prior iteration" (seen on 4-GPU
runs). This spawns 2 CPU processes (gloo, stub backbone): rank 0 always has no valid
heatmap label, rank 1 always has one. Checks, over several steps:

  1. no DDP error
  2. the heatmap head's gradient equals rank 1's local gradient / 2 (rank 0 adds exactly 0)
  3. the two ranks' weights stay identical
  4. single-process forward is unchanged: a batch without valid labels gives no heatmap
     gradient at all (AdamW skips the head, as before the fix)

Run from the repo root:  python tests/check_ddp_heatmap_skip.py
"""
from __future__ import annotations

import datetime
import os
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP


def _batch(valid: float) -> dict:
    import check_core as core

    b = core.make_batch()
    b[f"{core.CAM_HEAD}.heatmap_valid"] = torch.full((core.B,), valid)
    return b


def _head_grads(policy) -> list[torch.Tensor]:
    return [p.grad.detach().clone() if p.grad is not None else None
            for p in policy.model.heatmap_aux_heads.parameters()]


def _worker(rank: int, world: int, init_file: str, steps: int, out: str) -> None:
    import check_core as core

    import hsg.modeling as modeling

    modeling.DinoBackbone = core.StubBackbone
    from hsg.modeling import HSGPolicy

    # Short timeout: without the fix one rank raises while the other blocks in the
    # all-reduce — fail in ~1 min instead of hanging forever.
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world,
        timeout=datetime.timedelta(seconds=60),
    )
    torch.manual_seed(0)
    policy = HSGPolicy(core.make_config())
    policy.train()
    model = DDP(policy, broadcast_buffers=False)
    opt = torch.optim.AdamW(policy.get_optim_params(), lr=1e-3)
    batch = _batch(0.0 if rank == 0 else 1.0)
    result = {"ok": True, "grad_half": True}
    try:
        for _ in range(steps):
            torch.manual_seed(100 + rank)  # same per-rank RNG for the local reference below
            loss, _ = model(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            synced = _head_grads(policy)
            if rank == 1:
                # Local (un-reduced) gradient of rank 1 on the same weights and RNG state.
                ref = HSGPolicy(core.make_config())
                ref.load_state_dict(policy.state_dict())
                ref.train()
                torch.manual_seed(100 + rank)
                ref_loss, _ = ref.forward(batch)
                ref_loss.backward()
                local = _head_grads(ref)
                result["grad_half"] &= all(
                    torch.allclose(s, l / world, atol=1e-6) for s, l in zip(synced, local)
                )
            opt.step()
        flat = torch.cat([p.detach().flatten() for p in policy.parameters()])
        gathered = [torch.zeros_like(flat) for _ in range(world)]
        dist.all_gather(gathered, flat)
        result["same_weights"] = all(torch.equal(gathered[0], g) for g in gathered[1:])
    except RuntimeError as e:
        result = {"ok": False, "error": str(e).splitlines()[0]}
    torch.save(result, f"{out}.{rank}")
    if result["ok"]:
        dist.destroy_process_group()


def main() -> int:
    import check_core as core

    import hsg.modeling as modeling

    modeling.DinoBackbone = core.StubBackbone
    from hsg.modeling import HSGPolicy

    print("[1-3] 2-process DDP, rank 0 without heatmap labels")
    with tempfile.TemporaryDirectory() as td:
        init_file = os.path.join(td, "init")
        out = os.path.join(td, "res")
        try:
            mp.spawn(_worker, args=(2, init_file, 3, out), nprocs=2, join=True)
        except Exception as e:  # a worker died (e.g. gloo timeout) — read what was saved
            print(f"  worker exited abnormally: {type(e).__name__}")
        res = [
            torch.load(f"{out}.{r}") if os.path.exists(f"{out}.{r}") else {"ok": False, "error": "no result"}
            for r in range(2)
        ]
    failures = []
    if not all(r["ok"] for r in res):
        failures.append(f"DDP step failed: {[r.get('error') for r in res]}")
    else:
        if not res[1]["grad_half"]:
            failures.append("heatmap head gradient is not rank 1's gradient / 2")
        if not all(r["same_weights"] for r in res):
            failures.append("ranks diverged")
    for f in failures:
        print("  [FAIL]", f)
    if not failures:
        print("  [ok ] no DDP error; head grad = rank-1 grad / 2; ranks identical")

    print("[4] single process: no labels -> no heatmap gradient (unchanged behavior)")
    torch.manual_seed(0)
    policy = HSGPolicy(core.make_config())
    policy.train()
    loss, _ = policy.forward(_batch(0.0))
    loss.backward()
    untouched = all(g is None for g in _head_grads(policy))
    print(f"  [{'ok ' if untouched else 'FAIL'}] heatmap head has no gradient")
    if not untouched:
        failures.append("single-process behavior changed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
