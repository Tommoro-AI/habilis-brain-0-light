"""Summarize LIBERO eval JSONs written by scripts/libero_eval.py.

Usage: python scripts/libero_summary.py RUNS_DIR [--per-task]

Expects RUNS_DIR/<run>/eval/<checkpoint>_<mode>.json and prints, per run, one row per
checkpoint with the success rate of every evaluated command mode.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODES = ("original", "heldout", "swap", "hard", "typo")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs_dir", type=Path)
    p.add_argument("--per-task", action="store_true", help="Also print per-task rates.")
    args = p.parse_args()

    for run in sorted(d for d in args.runs_dir.iterdir() if (d / "eval").is_dir()):
        rows: dict[str, dict[str, dict]] = {}
        for js in sorted((run / "eval").glob("*.json")):
            ckpt, _, mode = js.stem.rpartition("_")
            if mode not in MODES:
                continue
            rows.setdefault(ckpt, {})[mode] = json.loads(js.read_text())
        if not rows:
            continue
        print(f"\n== {run.name}")
        print(f"{'checkpoint':<16}" + "".join(f"{m:>10}" for m in MODES))
        for ckpt in sorted(rows, key=lambda c: (c == "final", c)):
            cells = [
                f"{100 * rows[ckpt][m]['success_rate']:>9.1f}%" if m in rows[ckpt] else f"{'-':>10}"
                for m in MODES
            ]
            print(f"{ckpt:<16}" + "".join(cells))
            if args.per_task:
                for m, d in rows[ckpt].items():
                    rates = " ".join(f"{100 * t['success_rate']:.0f}" for t in d["per_task"])
                    print(f"{'':<16}  {m:<9} per task: {rates}")


if __name__ == "__main__":
    main()
