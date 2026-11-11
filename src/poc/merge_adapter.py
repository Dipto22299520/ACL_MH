"""Merge a LoRA adapter repo into its base model and save a plain model folder (CPU only).

    python -m src.poc.merge_adapter --adapter D:/models/BanglaLLM__BanglaLLama-3.2-1b-bangla-alpaca-orca-instruct-v0.0.1 \
        --base D:/models/BanglaLLM__BanglaLLama-3.2-1b-unolp-culturax-base-v0.0.1 \
        --out D:/models/BanglaLLM__BanglaLLama-3.2-1b-instruct-merged
"""
import sys
from pathlib import Path

_PYLIBS = Path(__file__).resolve().parents[2] / ".pylibs"
if _PYLIBS.exists():
    sys.path.insert(0, str(_PYLIBS))
sys.modules.setdefault("kernels", None)

import argparse  # noqa: E402

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
    merged.save_pretrained(a.out)
    AutoTokenizer.from_pretrained(a.adapter).save_pretrained(a.out)  # the adapter repo's tokenizer
    print(f"merged -> {a.out} ({sum(p.numel() for p in merged.parameters()) / 1e9:.2f}B params)")


if __name__ == "__main__":
    main()
