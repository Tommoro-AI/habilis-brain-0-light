"""Run the self-contained CPU check scripts under pytest.

Each ``check_*.py`` is a standalone script (``python tests/check_core.py``) that exits
non-zero on failure. They use a stub vision backbone, so no dataset, GPU or model download
is needed. ``check_trtc_golden.py --save/--compare`` additionally supports a golden
comparison against a real checkpoint; only its ``--unit`` mode runs here.
"""

from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent

CHECKS = [
    ("check_core.py", []),
    ("check_frozen_components.py", []),
    ("check_language_conditioning.py", []),
    ("check_ddp_heatmap_skip.py", []),
    ("check_trtc_golden.py", ["--unit"]),
    ("check_warp_rtc_alignment.py", ["--orbit"]),
    ("check_warp_rtc_alignment.py", ["--serving"]),
]


@pytest.mark.parametrize("script,args", CHECKS, ids=[" ".join([s, *a]) for s, a in CHECKS])
def test_check(script, args):
    proc = subprocess.run(
        [sys.executable, str(HERE / script), *args], capture_output=True, text=True, cwd=HERE.parent
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
