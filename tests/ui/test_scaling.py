"""Display scaling. Laptops usually run at 125% to 200%, where every size is rounded a little differently."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("scale", [1.25, 1.5, 1.75, 2.0])
def test_everything_still_fits_and_can_be_read(scale):
    done = subprocess.run(
        [sys.executable, "-m", "tests.ui.scaled_check"],
        cwd=REPO,
        env=os.environ | {"QT_QPA_PLATFORM": "offscreen", "QT_SCALE_FACTOR": str(scale)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {"scale": scale, "problems": []}
