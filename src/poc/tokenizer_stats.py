"""Tokenizer fertility per model: tokens per word on the Standard seeds vs on the dialect drafts.

    python -m src.poc.tokenizer_stats        # -> data/poc/tokenizer_fertility.json

Ratio = mean dialect fertility / Standard fertility. 1.0 = dialect text costs no extra tokens; above 1 =
the vocabulary fits Standard Bangla better than the dialects. Uses transformers 5 (.pylibs5), which loads
every tokenizer in the pool.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".pylibs5"))
sys.modules.setdefault("kernels", None)

import json  # noqa: E402

from transformers import AutoTokenizer  # noqa: E402

from ..common import load_config, read_jsonl, write_json  # noqa: E402
from ..seeds import load_seeds  # noqa: E402

MODELS = Path(os.environ.get("DMH_MODELS") or (r"D:\models" if os.name == "nt" else Path.home() / "dmh_models"))


def main():
    cfg = load_config()
    std = [s["text"] for s in load_seeds(cfg)]
    dr = {}
    for r in read_jsonl(cfg.path("drafts_dir") / "poc" / "v1" / "drafts.jsonl"):
        dr.setdefault(r["dialect"], []).append(r["text_bn_dialect"])
    out = {}
    for run in sorted((ROOT / "data" / "poc" / "mh").iterdir()):
        meta = run / "meta.json"
        if run.name.startswith("_") or not meta.exists():
            continue
        path = json.loads(meta.read_text(encoding="utf-8"))["model_path"]
        tok = AutoTokenizer.from_pretrained(path)

        def fert(texts):
            return sum(len(tok(t, add_special_tokens=False).input_ids) for t in texts) / sum(len(t.split()) for t in texts)

        fs = fert(std)
        fd = {d: fert(v) for d, v in dr.items()}
        out[run.name] = {"vocab": len(tok), "fertility_standard": round(fs, 3),
                         "fertility_dialect": {d: round(v, 3) for d, v in fd.items()},
                         "ratio": round(sum(fd.values()) / len(fd) / fs, 3)}
        print(f"{run.name:<45} vocab {len(tok):>6} | Std {fs:.2f} | ratio {out[run.name]['ratio']:.2f}", flush=True)
    write_json(ROOT / "data" / "poc" / "tokenizer_fertility.json", out)


if __name__ == "__main__":
    main()
