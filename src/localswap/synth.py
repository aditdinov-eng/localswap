"""Generated training data for a LoRA fine-tune of the extraction task.

The 20-item gold set (`data/dataset.jsonl`) is the test and must never be trained on. This
module writes training and validation lines from templates, with labels known by
construction and following `data/schema.md` exactly. Vendors are picked so none of them
overlaps a gold vendor (the vendor field is scored by containment, so even a substring would
leak), and no generated text equals a gold text. `tests/test_synth.py` checks both.

Each row carries the exact prompt the harness sends at eval time (`extract.build_prompt` with
`config.SCHEMA_FIELD_SPECS`) and the completion the model should learn, so training and
scoring can't drift apart.

    python -m localswap.synth --out finetune/data          # 1000 train + 200 val, seed 7
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

from .config import SCHEMA_FIELD_SPECS, SCHEMA_FIELDS
from .extract import build_prompt

# Vendor pools per category. Kept clear of every gold vendor (see GOLD_VENDOR_STEMS).
VENDORS: dict[str, list[str]] = {
    "meals": ["Warung Nasi Ayam Kedewatan", "Sari Organik", "Kopi Kultur", "Bebek Tepi Sawah", "Naughty Nuri's",
              "Starbucks Seminyak", "Clear Cafe", "Kynd Community", "Nasi Pedas Andika", "Pizza Fabbrica"],
    "transport": ["Gojek", "Maxim", "Kura-Kura Bus", "Pertamina", "Garuda Indonesia", "Lion Air", "Bali Scooter Rental",
                  "Ngurah Rai Parking", "AirAsia", "Citilink", "Jasa Marga", "Tol Nusa Dua"],
    "software": ["Notion", "Slack", "Vercel", "OpenAI", "Canva", "Dropbox", "Cloudflare", "DigitalOcean", "Linear",
                 "Supabase", "Hetzner", "1Password"],
    "office": ["Ace Hardware", "Informa", "Tokopedia", "Shopee", "Toko Buku Ganesha", "Electronic City", "Lazada"],
    "marketing": ["Meta Ads", "Google Ads", "Printhouse Denpasar", "Fiverr", "Mailchimp", "Bali Sign Studio", "TikTok Ads"],
    "gifts": ["Bali Buda", "Periplus", "Sogo", "Florist Kuta", "Tjok's Bakery"],
    "fees": ["PayPal", "Wise", "Stripe", "BCA", "Payoneer", "Mandiri", "Xendit"],
}

PHRASES: dict[str, list[str]] = {
    "meals": ["team lunch", "client dinner", "coffee meeting", "breakfast with the team", "lunch", "snacks for the workshop"],
    "transport": ["ride to the airport", "fuel", "flight to Jakarta", "scooter rental", "parking", "bus to Ubud",
                  "toll fee", "toll road", "e-toll top-up"],
    "software": ["monthly subscription", "annual plan", "API usage", "team plan", "hosting", "seat renewal"],
    "office": ["printer paper", "office chair", "stationery", "monitor stand", "desk lamp", "whiteboard markers"],
    "marketing": ["boosted post", "ad campaign", "banner printing", "flyers", "brochure design", "newsletter plan"],
    "gifts": ["client gift hamper", "thank-you gift", "birthday present for a client", "flowers for a partner"],
    "fees": ["transfer fee", "service fee", "bank admin fee", "payout fee", "currency conversion fee"],
}

PHRASES_ID: dict[str, list[str]] = {
    "meals": ["makan siang tim", "makan malam klien", "ngopi sama klien"],
    "transport": ["ojek ke bandara", "bensin", "parkir", "bayar tol", "isi saldo e-toll"],
    "software": ["langganan bulanan", "biaya hosting"],
    "office": ["kertas printer", "alat tulis kantor"],
    "marketing": ["iklan Instagram", "cetak spanduk"],
    "gifts": ["parsel untuk klien", "hadiah klien"],
    "fees": ["biaya transfer", "biaya admin bank"],
}

# Lower-case stems of every gold vendor (and obvious variants). A generated vendor containing
# one of these, or contained in one, would leak through the containment-scored vendor field.
GOLD_VENDOR_STEMS = [
    "warung bu made", "aws", "amazon", "grab", "figma", "revolver", "namecheap", "gramedia", "zoom", "blue bird",
    "bluebird", "locavore", "github", "snapy", "anthropic", "ikea", "netlify", "google workspace", "bali galeria",
    "upwork", "mcdonald",
]

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS_LONG = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
               "November", "December"]
DEFAULT_YEAR = 2026  # a date written without a year belongs to the books' current year (gold: "Jan 25" -> 2026-01-25)


def _idr(rng: random.Random) -> tuple[str, str]:
    """A rupiah amount as written, and its label (digits only)."""
    thousands = rng.choice([rng.randint(5, 99), rng.randint(100, 999), rng.randint(1000, 4999)])
    value = thousands * 1000 + (500 if rng.random() < 0.15 else 0)
    dotted = f"{value:,}".replace(",", ".")
    styles = [f"Rp {dotted}", f"Rp{dotted}", f"{dotted} IDR", f"IDR {value}", f"{value} rupiah", f"Rp {value}",
              f"IDR {dotted}"]
    if value % 1000 == 0:
        k = value // 1000
        styles += [f"{k}k", f"{k}rb", f"{k} ribu", f"{k}k rupiah", f"{k}k IDR"]
    return rng.choice(styles), str(value)


def _foreign(rng: random.Random) -> tuple[str, str, str]:
    """A USD/EUR/GBP amount as written, its label, and its currency code.

    A quarter are whole ("19"), a quarter end in ".00" ("289.00"), the rest have random cents. The
    first run had ".00" on only 1 of 292 foreign lines and read "$36.00" and "€289.00" as rupiah
    thousands ("3600", "28900"); round foreign prices are common, so they get their own share.
    """
    currency = rng.choice(["USD", "USD", "EUR", "GBP"])
    roll = rng.random()
    whole = roll < 0.25
    if whole:
        value = f"{rng.randint(1, 499)}"
    elif roll < 0.5:
        value = f"{rng.randint(1, 999)}.00"
    else:
        value = f"{rng.randint(1, 499)}.{rng.randint(0, 99):02d}"
    symbol = {"USD": "$", "EUR": "€", "GBP": "£"}[currency]
    styles = [f"{symbol}{value}", f"{currency} {value}", f"{value} {currency}"]
    if currency == "USD" and whole:
        styles.append(f"{value} dollars")
    return rng.choice(styles), value, currency


def _date(rng: random.Random) -> tuple[str, str]:
    """A date as written, and its ISO label. About a quarter of lines have no date."""
    if rng.random() < 0.25:
        return "", ""
    year = DEFAULT_YEAR if rng.random() < 0.8 else DEFAULT_YEAR - 1
    d = date(year, 1, 1) + timedelta(days=rng.randint(0, 364))
    styles = [
        d.isoformat(),
        f"{d.day:02d}/{d.month:02d}/{d.year}",
        f"{d.day} {MONTHS[d.month - 1]} {d.year}",
        f"{d.day:02d} {MONTHS[d.month - 1]} {d.year}",
        f"{MONTHS[d.month - 1]} {d.day} {d.year}",
        f"{d.day} {MONTHS_LONG[d.month - 1]} {d.year}",
        f"{d.year}/{d.month:02d}/{d.day:02d}",
    ]
    if d.year == DEFAULT_YEAR:
        styles.append(f"{MONTHS[d.month - 1]} {d.day}")
    return rng.choice(styles), d.isoformat()


def make_example(rng: random.Random) -> dict:
    """One generated line with its gold fields."""
    category = rng.choice(list(VENDORS))
    vendor = "" if (category == "gifts" and rng.random() < 0.5) or rng.random() < 0.05 else rng.choice(VENDORS[category])
    bahasa = rng.random() < 0.2
    phrase = rng.choice(PHRASES_ID[category] if bahasa else PHRASES[category])
    if rng.random() < 0.7:
        amount_text, amount, currency = (*_idr(rng), "IDR")
    else:
        amount_text, amount, currency = _foreign(rng)
    date_text, iso = _date(rng)
    on = f" {date_text}" if date_text else ""

    if bahasa:
        templates = [f"Bayar {vendor} {amount_text} untuk {phrase}" + (f" tgl {date_text}" if date_text else "")] if vendor \
            else [f"{phrase.capitalize()} {amount_text}" + (f" tgl {date_text}" if date_text else "")]
    elif vendor:
        templates = [
            f"{phrase.capitalize()} at {vendor} {amount_text}{on}",
            f"Paid {amount_text} to {vendor} for {phrase}" + (f" on {date_text}" if date_text else ""),
            f"{vendor} {phrase} - {amount_text}" + (f" - {date_text}" if date_text else ""),
            f"{vendor} invoice #{rng.randint(100, 9999)} {amount_text} {phrase}" + (f", billed {date_text}" if date_text else ""),
            f"{phrase.capitalize()} ({vendor}), total {amount_text}" + (f", {date_text}" if date_text else ""),
            f"{vendor}{on} {amount_text} {phrase}",
        ]
    else:
        templates = [
            f"{phrase.capitalize()}, {amount_text}" + (f", {date_text}" if date_text else ""),
            f"{phrase.capitalize()} {amount_text}" + (f" paid {date_text}" if date_text else ""),
        ]
    text = rng.choice(templates)
    fields = {"vendor": vendor, "amount": amount, "currency": currency, "date": iso, "category": category}
    return {"text": text, "fields": fields}


def to_pair(example: dict) -> dict:
    """Add the exact eval prompt and the completion to learn (compact JSON, then the stop marker)."""
    fields = {f: example["fields"][f] for f in SCHEMA_FIELDS}
    return {
        **example,
        "prompt": build_prompt(SCHEMA_FIELDS, example["text"], SCHEMA_FIELD_SPECS),
        "completion": " " + json.dumps(fields, ensure_ascii=False) + "\n\n",
    }


def generate(n: int, seed: int, exclude_texts: set[str] | None = None) -> list[dict]:
    """`n` unique examples, deterministic for a seed, never repeating a text in `exclude_texts`."""
    rng = random.Random(seed)
    seen = set(exclude_texts or ())
    out: list[dict] = []
    while len(out) < n:
        ex = make_example(rng)
        if ex["text"] in seen:
            continue
        seen.add(ex["text"])
        out.append(to_pair(ex))
    return out


def write_splits(out_dir: Path, gold_texts: set[str], n_train: int = 1000, n_val: int = 200, seed: int = 7) -> None:
    """Write train.jsonl and val.jsonl; val never repeats a train text, neither repeats gold."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train = generate(n_train, seed, exclude_texts=gold_texts)
    val = generate(n_val, seed + 1, exclude_texts=gold_texts | {r["text"] for r in train})
    for name, rows in (("train", train), ("val", val)):
        with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    from .config import DATASET_PATH
    from .dataset import load_dataset

    parser = argparse.ArgumentParser(description="Write generated LoRA training data for the extraction task.")
    parser.add_argument("--out", type=Path, default=Path("finetune/data"))
    parser.add_argument("--train", type=int, default=1000)
    parser.add_argument("--val", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    gold = {ex.text for ex in load_dataset(DATASET_PATH)}
    write_splits(args.out, gold, args.train, args.val, args.seed)
    print(f"wrote {args.train} train + {args.val} val to {args.out}")


if __name__ == "__main__":
    main()
