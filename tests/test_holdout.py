"""The 2026-11-21 holdout set: 20 lines written after the LoRA was trained, to test it on phrasing
and vendors it never saw. These tests keep it honest: no overlap with the gold set or with any
generated training line, and labels that follow data/schema.md."""

import re
from pathlib import Path

from localswap.cli import report_name
from localswap.config import CATEGORY_VALUES, DATASET_PATH, PROJECT_ROOT, SCHEMA_FIELDS
from localswap.dataset import load_dataset
from localswap.synth import GOLD_VENDOR_STEMS, VENDORS, generate

HOLDOUT = PROJECT_ROOT / "data" / "holdout-2026-11-21.jsonl"
ITEMS = load_dataset(HOLDOUT)


def test_twenty_lines_that_follow_the_schema():
    assert len(ITEMS) == 20
    for ex in ITEMS:
        f = ex.fields
        assert list(f) == SCHEMA_FIELDS
        assert re.fullmatch(r"\d+(\.\d{2})?", f["amount"]), ex.text
        assert f["currency"] in {"IDR", "USD", "EUR", "GBP"}
        assert f["date"] == "" or re.fullmatch(r"\d{4}-\d{2}-\d{2}", f["date"]), ex.text
        assert f["category"] in CATEGORY_VALUES
        if f["vendor"]:
            assert f["vendor"].lower() in ex.text.lower(), ex.text


def test_no_line_or_vendor_was_seen_in_gold_or_training():
    gold = load_dataset(DATASET_PATH)
    train_texts = {r["text"] for r in generate(1000, seed=7)} | {r["text"] for r in generate(200, seed=8)}
    seen_vendors = {v.lower() for pool in VENDORS.values() for v in pool} | set(GOLD_VENDOR_STEMS) | {
        ex.fields["vendor"].lower() for ex in gold if ex.fields["vendor"]
    }
    for ex in ITEMS:
        assert ex.text not in train_texts and ex.text not in {g.text for g in gold}
        v = ex.fields["vendor"].lower()
        if v:
            # vendors are scored by containment, so a substring either way would be a leak
            assert not any(v in s or s in v for s in seen_vendors), (v, [s for s in seen_vendors if v in s or s in v])


def test_another_test_set_gets_its_own_report():
    assert report_name(None) == "report.md"
    assert report_name(str(HOLDOUT)) == "report-holdout-2026-11-21.md"
