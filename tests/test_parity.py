"""ブラウザ版（demo/src/engine.js）が Python版と同じ結果を返すか（Node があるときだけ）。"""

import shutil
import subprocess
import sys

import pytest

from .conftest import ROOT, STATIC_128


@pytest.mark.skipif(shutil.which("node") is None or not STATIC_128.exists() or not (ROOT / "reports" / "retrieval.json").exists(),
                    reason="Node・静的埋め込み・評価結果のどれかがない")
def test_browser_engine_matches_python():
    subprocess.run([sys.executable, "demo/build.py"], cwd=ROOT, check=True, capture_output=True)
    r = subprocess.run(["node", "demo/parity_test.mjs"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
