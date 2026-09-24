"""Thin wrapper so `python eval/run_eval.py` works without installing the console script.

Downloads (if needed) and evaluates every model in the registry, writes results/report.md,
and prints the leaderboard. Prefer `localswap run` once the package is installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from localswap.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["run", *sys.argv[1:]]))
