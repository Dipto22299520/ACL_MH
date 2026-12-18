"""Environment check for the rerun: Python packages, GPU, bf16 maths, attention, both transformers versions, paths.

    python setup/check_env.py
Exits non-zero if something the pipeline needs is missing.
"""
import importlib.metadata as md
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ok = True


def say(flag, msg):
    global ok
    ok &= flag
    print(("OK   " if flag else "FAIL ") + msg, flush=True)


print(f"python {sys.version.split()[0]} | {platform.machine()} | {platform.platform()}")
for p in ["torch", "transformers", "tokenizers", "peft", "huggingface_hub", "accelerate", "sacrebleu", "openpyxl",
          "scikit-learn", "numpy", "PyYAML", "jsonschema", "sentencepiece"]:
    try:
        print(f"     {p:<16} {md.version(p)}")
    except md.PackageNotFoundError:
        say(False, f"{p} missing")

import torch  # noqa: E402

say(torch.cuda.is_available(), f"CUDA available (torch {torch.__version__}, CUDA {torch.version.cuda})")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"     GPU {p.name} | compute capability {p.major}.{p.minor} | {p.total_memory / 2**30:.0f} GiB visible")
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    say(torch.isfinite(a @ a).all().item(), "bf16 matmul")
    q = torch.randn(2, 4, 64, 32, device="cuda", dtype=torch.bfloat16)
    o = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
    say(torch.isfinite(o).all().item(), "scaled dot-product attention (sdpa)")

import transformers  # noqa: E402

say(transformers.__version__ == "4.57.1", f"main transformers = 4.57.1 (have {transformers.__version__})")
if os.environ.get("MODELS") and "Qwen3.5" not in os.environ["MODELS"]:
    print("SKIP .pylibs5 (transformers 5.x): no Qwen3.5 model in MODELS on this machine")
else:
    t5 = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, '.pylibs5'); import transformers, peft; "
                         "print(transformers.__version__, peft.__version__)"], cwd=ROOT, capture_output=True, text=True)
    say(t5.returncode == 0 and t5.stdout.startswith("5."),
        f".pylibs5 transformers for Qwen3.5: {t5.stdout.strip() or t5.stderr[-200:]}")

from src.common import adapters_dir, default_gpu_fraction, feats_dir, models_dir  # noqa: E402

print(f"     models {models_dir()} | adapters {adapters_dir()} | feature caches {feats_dir()} | "
      f"GPU memory cap {default_gpu_fraction()}")
say(models_dir().exists(), f"model folder exists ({models_dir()}; set DMH_MODELS to move it)")
for f in ["data/seeds/seeds.jsonl", "data/drafts/poc/v1/drafts.jsonl", "data/gold/all_dialects.xlsx",
          "data/curation/round1/row_order.json", "data/corpora/vashantor/raw"]:
    say((ROOT / f).exists(), f"data: {f}")
env = ROOT / ".env"
has_tok = bool(os.environ.get("HF_TOKEN_POC")) or env.exists() and any(ln.startswith("HF_TOKEN_POC=") and len(ln.strip()) > 14
                               for ln in env.read_text(encoding="utf-8").splitlines())
print(("OK   " if has_tok else "WARN ") + "HF_TOKEN_POC in the environment or .env (needed for the gated Llama / Gemma downloads)")
print("ALL OK" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
