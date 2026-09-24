"""Load the gold extraction set from JSONL.

Each line is one example: a raw `text` line and the `fields` a human verified from it.
We keep it as plain dicts — the harness pairs each item's gold `fields` with what a model
predicts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import DATASET_PATH


@dataclass(frozen=True)
class Example:
    """One labelled extraction case."""

    text: str
    fields: dict


def load_dataset(path: Path = DATASET_PATH) -> list[Example]:
    """Read a JSONL gold set. Blank lines are skipped; each row needs `text` and `fields`."""
    examples: list[Example] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "text" not in row or "fields" not in row:
                raise ValueError(f"{path}:{line_no} missing 'text' or 'fields'")
            examples.append(Example(text=row["text"], fields=row["fields"]))
    return examples
