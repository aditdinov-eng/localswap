"""QLoRA fine-tune for localswap's extraction task, then merge for GGUF export.

Runs on a free Kaggle/Colab GPU (T4/P100) with 4-bit QLoRA; `--cpu-smoke` runs the same code
path on a CPU with a tiny model and a few steps, to prove the pipeline before spending GPU time.

The rows come from `localswap.synth`: `prompt` is the exact text the harness sends at eval time,
`completion` is the JSON to learn. Loss is computed on the completion only.

    python train.py --data data --out out                                   # GPU, Qwen2.5-3B
    python train.py --data data --out out --cpu-smoke --model Qwen/Qwen2.5-0.5B-Instruct  # the official 0.5B repo

Writes out/adapter (LoRA weights), out/merged (full model, ready for convert_hf_to_gguf.py)
and out/val_report.json (exact-match on held-out generated lines, a sanity check only: the real
test is localswap's 20 hand-written gold lines, scored after GGUF export).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def encode(row: dict, tok, max_len: int) -> dict:
    """input_ids = prompt + completion + eos; labels mask the prompt with -100."""
    p = tok(row["prompt"], add_special_tokens=False)["input_ids"]
    c = tok(row["completion"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    if len(p) + len(c) > max_len:
        raise ValueError(f"row longer than --max-len {max_len}: {len(p) + len(c)} tokens")
    return {"input_ids": p + c, "labels": [-100] * len(p) + c}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        width = max(len(b["input_ids"]) for b in batch)
        ids, labels, mask = [], [], []
        for b in batch:
            gap = width - len(b["input_ids"])
            ids.append(b["input_ids"] + [self.pad_id] * gap)
            labels.append(b["labels"] + [-100] * gap)
            mask.append([1] * len(b["input_ids"]) + [0] * gap)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels), "attention_mask": torch.tensor(mask)}


def exact_match_on(model, tok, rows: list[dict]) -> dict:
    """Greedy-decode each held-out row on the model's own device and compare the parsed JSON to its fields."""
    model.eval()
    device = next(model.parameters()).device
    hits = 0
    misses = []
    for row in rows:
        enc = tok(row["prompt"], return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
        text = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).split("\n\n")[0]
        try:
            got = json.loads(text[text.find("{"): text.rfind("}") + 1])
        except ValueError:
            got = None
        if got == row["fields"]:
            hits += 1
        elif len(misses) < 10:
            misses.append({"text": row["text"], "want": row["fields"], "got": text.strip()})
    return {"n": len(rows), "exact": hits / max(len(rows), 1), "first_misses": misses}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--val-n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cpu-smoke", action="store_true", help="CPU, fp32, no 4-bit, a few steps on a few rows")
    args = ap.parse_args()

    cuda = torch.cuda.is_available() and not args.cpu_smoke
    train_rows = load_rows(args.data / "train.jsonl")
    val_rows = load_rows(args.data / "val.jsonl")[: args.val_n]
    if args.cpu_smoke:
        train_rows, val_rows = train_rows[:16], val_rows[:3]

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if cuda:
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant, device_map={"": 0})
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)

    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                             target_modules=TARGET_MODULES, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    train_ds = [encode(r, tok, args.max_len) for r in train_rows]
    # warmup as a step count: transformers 5.x removed `warmup_ratio`, `warmup_steps` works on 4.x and 5.x
    per_step = (args.batch * args.grad_accum) if not args.cpu_smoke else 2
    total_steps = 3 if args.cpu_smoke else int(-(-len(train_ds) // per_step) * args.epochs)
    targs = TrainingArguments(
        output_dir=str(args.out / "checkpoints"),
        num_train_epochs=args.epochs if not args.cpu_smoke else 1,
        max_steps=-1 if not args.cpu_smoke else 3,
        per_device_train_batch_size=args.batch if not args.cpu_smoke else 2,
        gradient_accumulation_steps=args.grad_accum if not args.cpu_smoke else 1,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, total_steps // 20),
        logging_steps=10 if not args.cpu_smoke else 1,
        save_strategy="no",
        report_to="none",
        fp16=cuda,
        seed=args.seed,
        remove_unused_columns=False,
        use_cpu=not cuda,
    )
    Trainer(model=model, args=targs, train_dataset=train_ds, data_collator=Collator(tok.pad_token_id)).train()

    report = exact_match_on(model, tok, val_rows)
    print(f"held-out generated lines: exact {report['exact']:.3f} on {report['n']}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "val_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    model.save_pretrained(str(args.out / "adapter"))

    # Merge into full-precision base weights (not the 4-bit ones) so GGUF conversion sees a plain model.
    del model
    if cuda:
        torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16 if cuda else torch.float32)
    merged = PeftModel.from_pretrained(base, str(args.out / "adapter")).merge_and_unload()
    merged.save_pretrained(str(args.out / "merged"), safe_serialization=True)
    tok.save_pretrained(str(args.out / "merged"))
    print(f"merged model written to {args.out / 'merged'}")


if __name__ == "__main__":
    main()
