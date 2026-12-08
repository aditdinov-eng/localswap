"""Build lora_extraction.ipynb: one self-contained notebook for a free Kaggle or Colab GPU.

The notebook carries the localswap package, the 20-line gold set, the generated training data
and the two scripts as one compressed blob, so nothing has to be uploaded by hand. Rebuild after
changing any of them:

    python finetune/build_notebook.py
"""

from __future__ import annotations

import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "finetune" / "lora_extraction.ipynb"

FILES = [
    *sorted((ROOT / "src" / "localswap").glob("*.py")),
    ROOT / "data" / "dataset.jsonl",
    # FILES is only what gets packed into the notebook. Training reads finetune/data/train.jsonl and
    # nothing else (train.py --data data), so the gold set and this holdout are used for scoring only.
    ROOT / "data" / "holdout-2026-11-21.jsonl",
    ROOT / "finetune" / "train.py",
    ROOT / "finetune" / "eval_gold.py",
    ROOT / "finetune" / "data" / "train.jsonl",
    ROOT / "finetune" / "data" / "val.jsonl",
]


def blob() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for f in FILES:
            tar.add(f, arcname=f"ls/{f.relative_to(ROOT).as_posix()}")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def build() -> dict:
    cells = [
        md("""
# LoRA fine-tune: Qwen2.5-3B on localswap's expense extraction

Goal: lift Qwen2.5-3B past localswap's quality bar (F1 >= 0.80, exact-match >= 0.60 on 20 hand-written
expense lines), which the base 3B missed (exact 0.50) and only the 7B cleared.

**Settings.** Kaggle: Accelerator **GPU T4 x2** or **P100**, Internet **on**. Colab: Runtime > Change runtime
type > **T4 GPU**. Then Run All. Nothing here needs a token or an account beyond the notebook host.

Steps: unpack files -> score the base 3B on the gold set -> QLoRA train on 1,000 generated lines -> score the
fine-tuned 3B on the same gold set -> export a Q4_K_M GGUF for CPU scoring with localswap.

The training data is generated (`localswap.synth`): no gold line or gold vendor is in it. The gold set and the
20-line holdout (`data/holdout-2026-11-21.jsonl`) are used for scoring only. This notebook first ran end to end,
GGUF export included, on a Kaggle T4 x2 on 2026-11-21.
"""),
        code("""
!pip install -q -U peft bitsandbytes accelerate
import torch, transformers, peft
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE - switch the accelerator to a GPU")
"""),
        code(f"""
# Unpack localswap (package, gold set), the generated data and the scripts into ./ls
import base64, io, tarfile, os
BLOB = "{blob()}"
archive = tarfile.open(fileobj=io.BytesIO(base64.b64decode(BLOB)), mode="r:gz")
for m in archive.getmembers():  # refuse anything that could land outside ./ls, on any Python version
    if not m.isfile() or m.name.startswith("/") or ".." in m.name.split("/") or not m.name.startswith("ls/"):
        raise ValueError(f"unexpected archive member: {{m.name}}")
try:
    archive.extractall(".", filter="data")  # Python 3.11.4+ / 3.12+
except TypeError:
    archive.extractall(".")  # older Python: members were checked above
WORK = os.getcwd()
print("unpacked into", WORK + "/ls")
"""),
        code("""
# 1. Base model on the 20 gold lines and the 20 holdout lines (same prompt, parser and metrics as localswap)
!cd ls/finetune && PYTHONPATH=../src python eval_gold.py --model Qwen/Qwen2.5-3B-Instruct --name base-3b
!cd ls/finetune && PYTHONPATH=../src python eval_gold.py --model Qwen/Qwen2.5-3B-Instruct --name base-3b-holdout --data ../data/holdout-2026-11-21.jsonl
"""),
        code("""
# 2. QLoRA fine-tune (4-bit base, LoRA r=16 on all attention and MLP projections, 2 epochs, loss on the JSON only)
!cd ls/finetune && PYTHONPATH=../src python train.py --data data --out out
"""),
        code("""
# 3. Fine-tuned model on the same 20 gold lines
!cd ls/finetune && PYTHONPATH=../src python eval_gold.py --model out/merged --name lora-3b
!cd ls/finetune && PYTHONPATH=../src python eval_gold.py --model out/merged --name lora-3b-holdout --data ../data/holdout-2026-11-21.jsonl
"""),
        code("""
# 4. Export a Q4_K_M GGUF (same quantization as localswap's base 3B) for CPU scoring at home
!git clone -q --depth 1 https://github.com/ggml-org/llama.cpp
!pip install -q gguf sentencepiece protobuf
!PYTHONPATH=llama.cpp/gguf-py python llama.cpp/convert_hf_to_gguf.py ls/finetune/out/merged --outtype f16 --outfile lora-3b-f16.gguf
!cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF > /dev/null && cmake --build llama.cpp/build --target llama-quantize -j 4 > /dev/null
!llama.cpp/build/bin/llama-quantize lora-3b-f16.gguf qwen2.5-3b-expense-lora-q4_k_m.gguf Q4_K_M
!ls -la *.gguf
"""),
        code("""
# 5. Bundle the small results for download (the GGUF is downloaded separately, about 2 GB)
!cd ls/finetune && zip -qr ../../lora_results.zip gold_reports out/val_report.json out/adapter
!ls -la lora_results.zip
"""),
        md("""
**What to send back:** `qwen2.5-3b-expense-lora-q4_k_m.gguf` and `lora_results.zip` (Kaggle: the Output panel;
Colab: the Files panel). The zip has both gold-set reports, the held-out check and the LoRA adapter.
"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=1), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")
