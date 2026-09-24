"""CI regression gate.

Reads a results JSON produced by a prior run (or runs a named model now) and exits
non-zero if it fails the swap thresholds — so a quality drop breaks the build instead of
shipping. Kept dependency-light: it only needs the pure gate + a report object.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from localswap.config import find_model  # noqa: E402
from localswap.dataset import load_dataset  # noqa: E402
from localswap.gate import check  # noqa: E402
from localswap.harness import run_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(prog="ci_gate")
    parser.add_argument("--model", required=True, help="registry model name to gate")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    spec = find_model(args.model)
    if spec is None:
        sys.exit(f"unknown model '{args.model}'")

    examples = load_dataset()
    items = examples[: args.limit] if args.limit else examples
    report = run_model(spec, items)
    result = check(report)

    status = "PASS" if result.passed else "FAIL"
    print(f"[{status}] {report.model}: F1={report.f1:.3f} exact={report.exact_rate:.3f} "
          f"p95={report.p95_latency_s:.1f}s")
    if not result.passed:
        for reason in result.reasons:
            print(f"  - {reason}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
