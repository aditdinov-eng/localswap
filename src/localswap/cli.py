"""Command-line entry point.

    localswap pull  [--model NAME]   download GGUF weights (verify a repo/filename)
    localswap run   [--model NAME]   run the eval and write results/report.md
    localswap smoke                  prove the pipeline on the tiny model, a few items

With no --model, `run` uses the smoke model plus every candidate in the registry.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import RESULTS_DIR, SMOKE_MODEL, all_models, find_model
from .dataset import load_dataset
from .gate import check
from .harness import ModelReport, run_model
from .report import render


def _resolve_models(name: str | None):
    if name is None:
        return all_models()
    spec = find_model(name)
    if spec is None:
        known = ", ".join(m.name for m in all_models())
        sys.exit(f"unknown model '{name}'. known: {known}")
    return [spec]


def _run(specs, examples, limit: int | None) -> list[ModelReport]:
    items = examples[:limit] if limit else examples
    reports: list[ModelReport] = []
    for spec in specs:
        print(f"-> {spec.name}: running {len(items)} items on CPU ...", flush=True)
        report = run_model(spec, items)
        print(f"  F1={report.f1:.3f} exact={report.exact_rate:.3f} "
              f"p95={report.p95_latency_s:.1f}s", flush=True)
        reports.append(report)
    return reports


def report_name(data: str | None) -> str:
    """The gold set writes report.md; any other --data file gets its own report, so neither overwrites the other."""
    return "report.md" if data is None else f"report-{Path(data).stem}.md"


def _write_report(reports: list[ModelReport], name: str = "report.md") -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / name
    out.write_text(render(reports), encoding="utf-8")
    print(f"\nwrote {out}")


def main(argv: list[str] | None = None) -> int:
    # Keep Unicode output working on Windows consoles (cp1252 default).
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="localswap")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pull = sub.add_parser("pull", help="download GGUF weights for a model")
    p_pull.add_argument("--model", default=None)

    p_run = sub.add_parser("run", help="run the full eval and write a report")
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--limit", type=int, default=None, help="cap items (faster on CPU)")
    p_run.add_argument("--data", default=None, help="score another JSONL test set instead of data/dataset.jsonl")

    sub.add_parser("smoke", help="prove the pipeline on the tiny model, 3 items")

    args = parser.parse_args(argv)

    if args.command == "pull":
        from .runner import ensure_model
        for spec in _resolve_models(args.model):
            print(f"pulling {spec.repo_id}/{spec.filename} ...")
            print(f"  -> {ensure_model(spec)}")
        return 0

    examples = load_dataset()

    if args.command == "smoke":
        reports = _run([SMOKE_MODEL], examples, limit=3)
        _write_report(reports)
        return 0

    if args.command == "run":
        if args.data:
            examples = load_dataset(Path(args.data))
        reports = _run(_resolve_models(args.model), examples, limit=args.limit)
        # report_name() and _write_report(reports, name) are defined above in this module
        _write_report(reports, report_name(args.data))
        return 0 if any(check(r).passed for r in reports) else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
