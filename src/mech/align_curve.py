"""Task-free alignment curve: how close are dialect and Standard sentences inside the model, layer by layer?

Uses Vashantor test pairs only (general sentences, no mental-health content, never seen by D's training).
Each sentence is fed alone (no prompt); its hidden state at every layer is mean-pooled over its tokens.

Per dialect and layer:
  ret        retrieval@1: the dialect sentence's nearest Standard sentence (cosine) is its own twin
  ret_c      the same after subtracting each variety's mean vector (ignores a constant dialect offset)
  pair_gap   mean cosine of true pairs minus mean cosine of all other pairs
States: base model; base + D (Vashantor adapter merged); base + copy control (stdcopy adapter merged).

    python -m src.mech.align_curve --model D:/models/Qwen__Qwen3-1.7B
    python -m src.mech.align_curve --model ... --states base --limit 100      # smoke test
Writes data/poc/mech/<name>/align.json
"""
import os
import sys
from pathlib import Path

_PYLIBS = Path(__file__).resolve().parents[2] / os.environ.get("POC_PYLIBS", ".pylibs")
if _PYLIBS.exists():
    sys.path.insert(0, str(_PYLIBS))
sys.modules.setdefault("kernels", None)  # broken global 'kernels' package; not used

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from ..common import adapters_dir, cap_gpu, default_gpu_fraction, feats_dir, load_config, now_iso, write_json  # noqa: E402
from ..mt.data import load_split  # noqa: E402
from ..progress import bar  # noqa: E402

STATE_ADAPTER = {"base": None, "D": "vashantor", "copy": "stdcopy"}


@torch.no_grad()
def pooled_states(model, tok, texts, device, batch):
    """-> float32 tensor [n_layers + 1, len(texts), hidden]: mean over each sentence's own tokens (BOS excluded)."""
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    enc = [bos + tok(t, add_special_tokens=False).input_ids for t in texts]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out = None
    body = model.get_decoder() if hasattr(model, "get_decoder") else model.model  # no LM head: logits not needed
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    for k in bar(range(0, len(order), batch), desc="encode", unit="batch", leave=False):
        b = order[k:k + batch]
        L = max(len(enc[i]) for i in b)
        ids = torch.full((len(b), L), pad, dtype=torch.long)
        att = torch.zeros((len(b), L), dtype=torch.long)
        for r, i in enumerate(b):
            ids[r, :len(enc[i])], att[r, :len(enc[i])] = torch.tensor(enc[i]), 1
        hs = body(input_ids=ids.to(device), attention_mask=att.to(device), output_hidden_states=True).hidden_states
        w = att.to(device).float()
        if bos:
            w[:, 0] = 0.0
        w = (w / w.sum(1, keepdim=True)).unsqueeze(-1)
        pooled = torch.stack([(h.float() * w).sum(1) for h in hs]).cpu()  # [layers+1, b, hidden]
        if out is None:
            out = torch.zeros(pooled.shape[0], len(texts), pooled.shape[2])
        out[:, b] = pooled
    return out


def metrics(dia, std):
    """dia, std: [layers+1, n, hidden], row i of each is a translation pair."""
    n = dia.shape[1]
    eye = torch.eye(n, dtype=torch.bool)
    res = {"ret": [], "ret_c": [], "pair_gap": []}
    for layer in range(dia.shape[0]):
        d, s = dia[layer], std[layer]
        for key, (a, b) in {"ret": (d, s), "ret_c": (d - d.mean(0), s - s.mean(0))}.items():
            sim = torch.nn.functional.normalize(a, dim=1) @ torch.nn.functional.normalize(b, dim=1).T
            res[key].append(round((sim.argmax(1) == torch.arange(n)).float().mean().item(), 4))
            if key == "ret":
                res["pair_gap"].append(round((sim[eye].mean() - sim[~eye].mean()).item(), 4))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", help="default: folder name after '__'")
    ap.add_argument("--states", default="base,D,copy")
    ap.add_argument("--dialects", help="default: config poc.dialects")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, help="first N pairs per dialect (smoke tests)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--adapter-dir", default=str(adapters_dir()))
    ap.add_argument("--gpu-fraction", type=float, default=default_gpu_fraction())
    ap.add_argument("--config")
    a = ap.parse_args()

    cfg = load_config(a.config)
    device = "cuda"
    cap_gpu(a.gpu_fraction)
    name = a.name or Path(a.model).name.split("__")[-1]
    dialects = a.dialects.split(",") if a.dialects else cfg["poc"]["dialects"]
    out_dir = Path(cfg.path("drafts_dir")).parent / "poc" / "mech" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "align.json"
    result = json.loads(path.read_text(encoding="utf-8")) if path.exists() and not a.limit else {}
    result.update({"name": name, "model_path": a.model, "split": a.split, "updated": now_iso(),
                   "transformers": transformers.__version__, "pooling": "mean over sentence tokens, BOS excluded"})
    result.setdefault("states", {})

    pairs = {d: load_split(cfg, d, a.split)[:a.limit] if a.limit else load_split(cfg, d, a.split) for d in dialects}
    tok = AutoTokenizer.from_pretrained(a.model)
    attn = "eager" if "gemma" in a.model.lower() or "tiger" in a.model.lower() else "sdpa"
    from peft import PeftModel

    for state in bar(a.states.split(","), desc=f"{name} align states", unit="state"):
        t = time.time()
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation=attn).to(device)
        if STATE_ADAPTER[state]:
            adir = Path(a.adapter_dir) / name / STATE_ADAPTER[state]
            if not (adir / "adapter_config.json").exists():
                print(f"   {state}: no adapter at {adir}, skipped", flush=True)
                continue
            model = PeftModel.from_pretrained(model, str(adir)).merge_and_unload()
        model.eval()
        per = {}
        for d in bar(dialects, desc=f"{state} dialects", unit="dialect", leave=False):
            ps = pairs[d]
            dia = pooled_states(model, tok, [p["dialect_text"] for p in ps], device, a.batch)
            std = pooled_states(model, tok, [p["standard"] for p in ps], device, a.batch)
            per[d] = {"n": len(ps), **metrics(dia, std)}
        result["states"][state] = per
        result["n_layers"] = len(next(iter(per.values()))["ret"]) - 1
        del model
        gc.collect()  # PEFT's merge leaves reference cycles; without this the previous state stays on the GPU
        torch.cuda.empty_cache()
        mean_c = [sum(per[d]["ret_c"][i] for d in dialects) / len(dialects) for i in range(result["n_layers"] + 1)]
        peak = max(range(len(mean_c)), key=lambda i: mean_c[i])
        print(f"   {name} {state}: centred retrieval (mean of {len(dialects)} dialects) peaks at layer {peak}/"
              f"{result['n_layers']} = {mean_c[peak]:.3f}; last layer {mean_c[-1]:.3f} ({time.time() - t:.0f}s)", flush=True)
        for d in dialects:
            r = per[d]["ret_c"]
            pk = max(range(len(r)), key=lambda i: r[i])
            print(f"      {d:<11} peak L{pk:<3} {r[pk]:.3f} | last {r[-1]:.3f}", flush=True)
    if not a.limit:
        write_json(path, result)
        print(f"   -> {path}", flush=True)


if __name__ == "__main__":
    main()
