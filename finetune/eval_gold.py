"""Score a Hugging Face model (base or fine-tuned) on localswap's 20 gold lines.

Uses localswap's own harness (`evaluate_model`: same prompt, same JSON recovery, same field
metrics and exact-match), with a transformers generator in place of llama.cpp, so base and
fine-tuned models are compared on equal terms. Quality only: latency here is GPU or fp32 CPU,
not the CPU GGUF latency the gate's p95 bar is about.

    python eval_gold.py --model Qwen/Qwen2.5-3B-Instruct --name base-3b
    python eval_gold.py --model out/merged --name lora-3b
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from localswap.config import GATE_MIN_EXACT, GATE_MIN_F1, MAX_TOKENS
from localswap.dataset import load_dataset
from localswap.extract import parse_json
from localswap.config import SCHEMA_FIELDS
from localswap.harness import evaluate_model
from localswap.runner import Generation

STOPS = ["\n\n", "Text:"]  # the same stop strings runner.generate passes to llama.cpp


class StopOnStrings(StoppingCriteria):
    """Stop once the newly generated text contains a stop string (works on transformers 4.x and 5.x)."""

    def __init__(self, tok, prompt_len: int):
        self.tok, self.prompt_len = tok, prompt_len

    def __call__(self, input_ids, scores, **kwargs):
        tail = self.tok.decode(input_ids[0][self.prompt_len:], skip_special_tokens=True)
        done = any(s in tail for s in STOPS)
        return torch.tensor([done], device=input_ids.device)


def make_generator(model, tok, log: list):
    device = next(model.parameters()).device

    def generate(prompt: str) -> Generation:
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        n = enc["input_ids"].shape[1]
        start = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id,
                                 stopping_criteria=StoppingCriteriaList([StopOnStrings(tok, n)]))
        latency = time.perf_counter() - start
        new = out[0][n:]
        text = tok.decode(new, skip_special_tokens=True)
        for stop in STOPS:  # trim exactly like llama.cpp's stop list does
            text = text.split(stop)[0]
        log.append(text)
        return Generation(text=text, latency_s=latency, completion_tokens=int(new.shape[0]))

    return generate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, default=Path("gold_reports"))
    ap.add_argument("--limit", type=int, default=0, help="score only the first N gold lines (smoke runs)")
    ap.add_argument("--data", type=Path, default=None, help="another JSONL test set (e.g. ../data/holdout-2026-11-21.jsonl)")
    args = ap.parse_args()

    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16 if cuda else torch.float32)
    model.to("cuda" if cuda else "cpu").eval()

    examples = load_dataset(args.data) if args.data else load_dataset()
    if args.limit:
        examples = examples[: args.limit]
    raw: list[str] = []
    report = evaluate_model(args.name, make_generator(model, tok, raw), examples)
    passed = report.f1 >= GATE_MIN_F1 and report.exact_rate >= GATE_MIN_EXACT
    print(f"{args.name}: F1 {report.f1:.3f}  exact {report.exact_rate:.3f}  on {report.n} gold lines  "
          f"quality bar {'PASS' if passed else 'FAIL'} (F1 >= {GATE_MIN_F1}, exact >= {GATE_MIN_EXACT})")

    rows = []
    for ex, text in zip(examples, raw):
        got = parse_json(text, SCHEMA_FIELDS)
        rows.append({"text": ex.text, "want": ex.fields, "got": got, "wrong_fields": [f for f in SCHEMA_FIELDS if str(got[f]) != ex.fields.get(f, "")]})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps({
        "model": args.model, "name": args.name, "n": report.n, "f1": report.f1, "exact": report.exact_rate,
        "precision": report.tally.precision, "recall": report.tally.recall, "quality_bar_passed": passed,
        "rows": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
