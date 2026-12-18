"""Layer-wise linear probes on the frozen model: is the risk tier readable from dialect text, at which layer, and does
a reader trained on Standard transfer to dialect?

Items: the 201 seeds (Standard) and their 5 Gemini dialect drafts; the same 5 folds by triplet as mh_cls (seed 2027).
Features per layer (index 0 = token embeddings ... last = final layer):
  free   the message alone, no prompt, mean over its tokens (BOS excluded): the same view as align_curve
  pmean  the message inside the mh_cls classification prompt, mean over the message's own tokens
  plast  the classification prompt's last token (the position the answer is generated from)
Probe: ridge classifier on standardised features (one-hot targets, closed form). The ridge strength is picked by
3-fold inner CV grouped by triplet on the training items only. Riskiness for the triplet test = score(high) - score(low).

Probes (train -> test; test items always come from triplets of the held-out fold):
  std       Standard -> Standard and each dialect       does a reader trained on Standard transfer?
  std_vs    as std, but each dialect's features are first shifted by (Standard mean - dialect mean) measured on
            Vashantor test pairs (general sentences, no mental-health content, no labels)
  std_self  as std, but each variety is shifted to the Standard mean of the MH items themselves (no labels; uses
            the unlabelled dialect inputs)
  dia       all 5 dialects -> each dialect                is the risk information there at all?
  lodo      the other 4 dialects -> the 5th               unseen dialect
Layer 0 (token embeddings: a bag of tokens) is the lexical baseline for every probe.

    python -m src.mech.probe --model D:/models/Qwen__Qwen3-1.7B
    python -m src.mech.probe --model ... --states base --kinds free --limit-vash 50     # smoke test
Writes data/poc/mech/<name>/probe.json and probe_scores_<state>_<kind>.pt (out-of-fold item scores, all layers);
hidden-state features are cached in --feat-dir/<name>/<state>.pt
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
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from ..common import adapters_dir, cap_gpu, default_gpu_fraction, feats_dir, load_config, now_iso, write_json  # noqa: E402
from ..mt.data import load_split  # noqa: E402
from ..poc.mh_cls import FIELDS, Fmt, folds_by_triplet, load_items  # noqa: E402
from ..poc.mh_report import macro_f1  # noqa: E402
from ..progress import bar  # noqa: E402

RISK = FIELDS["risk_tier"]
STATE_ADAPTER = {"base": None, "D": "vashantor", "copy": "stdcopy"}
KINDS = ["free", "pmean", "plast"]
PROBES = ["std", "std_vs", "std_self", "dia", "lodo"]
C_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0]  # ridge strength = c * hidden size


# ---------------------------------------------------------------- features
def free_inputs(tok, texts):
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    seqs, sels = [], []
    for t in texts:
        ids = bos + tok(t, add_special_tokens=False).input_ids
        seqs.append(ids)
        sels.append(list(range(len(bos), len(ids))))
    return seqs, sels


def prompt_inputs(tok, fmt, texts):
    """Token ids of the mh_cls prompt and the positions of the message's own tokens."""
    seqs, sels = [], []
    for t in texts:
        p = fmt.prompt(t)
        body = t if t in p else t.strip()
        start = p.rfind(body)  # the message is the last thing in the prompt
        if start < 0:
            raise ValueError(f"message not found in prompt: {t[:40]!r}")
        enc = tok(p, add_special_tokens=False, return_offsets_mapping=True)
        end = start + len(body)
        sel = [j for j, (s, e) in enumerate(enc["offset_mapping"]) if e > start and s < end]
        if not sel:
            raise ValueError(f"no message tokens found: {t[:40]!r}")
        seqs.append(enc["input_ids"])
        sels.append(sel)
    return seqs, sels


@torch.no_grad()
def encode(body, seqs, sels, pad, device, max_tokens, last):
    """-> (mean over each sequence's selected positions [layers+1, n, H], last-token states or None), float32 CPU."""
    n = len(seqs)
    order = sorted(range(n), key=lambda i: len(seqs[i]))
    mean_out = last_out = None
    k = 0
    pb = bar(total=n, desc="encode", unit="text", leave=False)
    while k < n:
        b = [order[k]]
        k += 1
        while k < n and (len(b) + 1) * len(seqs[order[k]]) <= max_tokens:
            b.append(order[k])
            k += 1
        L = max(len(seqs[i]) for i in b)
        ids = torch.full((len(b), L), pad, dtype=torch.long)
        att = torch.zeros((len(b), L), dtype=torch.long)
        w = torch.zeros((len(b), L))
        for r, i in enumerate(b):
            ids[r, :len(seqs[i])] = torch.tensor(seqs[i])
            att[r, :len(seqs[i])] = 1
            w[r, sels[i]] = 1.0
        hs = body(input_ids=ids.to(device), attention_mask=att.to(device), output_hidden_states=True).hidden_states
        w = (w / w.sum(1, keepdim=True)).to(device)
        pooled = torch.stack([torch.einsum("blh,bl->bh", h.float(), w) for h in hs]).cpu()
        if mean_out is None:
            mean_out = torch.zeros(pooled.shape[0], n, pooled.shape[2])
            last_out = torch.zeros_like(mean_out) if last else None
        mean_out[:, b] = pooled
        if last:
            rows = torch.arange(len(b), device=device)
            pos = torch.tensor([len(seqs[i]) - 1 for i in b], device=device)
            last_out[:, b] = torch.stack([h[rows, pos].float() for h in hs]).cpu()
        del hs
        pb.update(len(b))
    pb.close()
    return mean_out, last_out


def all_kinds(body, tok, fmt, texts, pad, device, max_tokens, kinds):
    out = {}
    if "free" in kinds:
        out["free"] = encode(body, *free_inputs(tok, texts), pad, device, max_tokens, last=False)[0]
    if "pmean" in kinds or "plast" in kinds:
        m, la = encode(body, *prompt_inputs(tok, fmt, texts), pad, device, max_tokens, last="plast" in kinds)
        if "pmean" in kinds:
            out["pmean"] = m
        if "plast" in kinds:
            out["plast"] = la
    return out


def extract(a, cfg, name, state, items, dialects, kinds, device):
    tok = AutoTokenizer.from_pretrained(a.model)
    fmt = Fmt(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    attn = "eager" if "gemma" in a.model.lower() or "tiger" in a.model.lower() else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation=attn).to(device)
    if STATE_ADAPTER[state]:
        from peft import PeftModel
        adir = Path(a.adapter_dir) / name / STATE_ADAPTER[state]
        if not (adir / "adapter_config.json").exists():
            raise FileNotFoundError(f"no adapter at {adir}")
        model = PeftModel.from_pretrained(model, str(adir)).merge_and_unload()
    model.eval()
    body = model.get_decoder() if hasattr(model, "get_decoder") else model.model
    t = time.time()
    feats = all_kinds(body, tok, fmt, [it["text"] for it in items], pad, device, a.max_tokens, kinds)
    print(f"   {state}: MH features {time.time() - t:.0f}s", flush=True)
    t = time.time()
    vash = {k: {} for k in kinds}
    for d in bar(dialects, desc=f"{state} Vashantor offsets", unit="dialect", leave=False):
        ps = load_split(cfg, d, "test")[:a.limit_vash] if a.limit_vash else load_split(cfg, d, "test")
        fd = all_kinds(body, tok, fmt, [p["dialect_text"] for p in ps], pad, device, a.max_tokens, kinds)
        fs = all_kinds(body, tok, fmt, [p["standard"] for p in ps], pad, device, a.max_tokens, kinds)
        for k in kinds:
            vash[k][d] = fs[k].mean(1) - fd[k].mean(1)  # [layers+1, H]: Standard mean minus dialect mean
    print(f"   {state}: Vashantor offsets {time.time() - t:.0f}s", flush=True)
    del model, body
    gc.collect()
    torch.cuda.empty_cache()
    return {"feats": feats, "vash_off": vash}


# ---------------------------------------------------------------- probes
def ridge_duals(A, Yc, alphas):
    """Dual ridge coefficients for each alpha: [len(alphas), n, classes]."""
    ev, U = torch.linalg.eigh(A @ A.T)
    UtY = U.T @ Yc
    return torch.stack([U @ (UtY / (ev + al).unsqueeze(1)) for al in alphas])


class Ridge:
    def __init__(self, X, y, groups, n_inner=3):
        self.mu = X.mean(0)
        sd = X.std(0)
        self.sd = sd + 1e-3 * sd.median() + 1e-8  # floor: a feature that never varies in training cannot explode
        A = (X - self.mu) / self.sd
        alphas = [c * A.shape[1] for c in C_GRID]
        Y = torch.nn.functional.one_hot(y, 3).float()
        ug = sorted(set(groups))
        random.Random(0).shuffle(ug)
        gf = {g: i % n_inner for i, g in enumerate(ug)}
        f = torch.tensor([gf[g] for g in groups], device=X.device)
        correct = torch.zeros(len(alphas), device=X.device)
        for i in range(n_inner):
            tr, te = f != i, f == i
            ybar = Y[tr].mean(0)
            S = (A[te] @ A[tr].T) @ ridge_duals(A[tr], Y[tr] - ybar, alphas) + ybar
            correct += (S.argmax(-1) == y[te]).float().sum(-1)
        self.c = max(range(len(alphas)), key=lambda j: (round(correct[j].item()), j))  # ties -> stronger ridge
        self.ybar = Y.mean(0)
        self.A = A
        self.dual = ridge_duals(A, Y - self.ybar, [alphas[self.c]])[0]

    def scores(self, X):
        return ((X - self.mu) / self.sd) @ self.A.T @ self.dual + self.ybar


def run_probes(items, fold_of, X_all, vash_off, dialects, device, n_folds):
    """X_all [layers+1, N, H] -> ({probe: {"f1"|"tri"|"rec": {variety: [per layer]}}, "ridge_c_mode": ...},
    out-of-fold item scores [probes, layers+1, N, 3] (NaN where a probe does not score an item, e.g. dia on Standard))."""
    n_layers = X_all.shape[0]
    item_scores = torch.full((len(PROBES), n_layers, len(items), 3), float("nan"))
    y_all = torch.tensor([RISK.index(it["gold"]["risk_tier"]) for it in items], device=device)
    var = [it["variety"] for it in items]
    tid = [it["tid"] for it in items]
    by_var = defaultdict(list)
    for i, v in enumerate(var):
        by_var[v].append(i)
    out = {p: {"f1": defaultdict(list), "tri": defaultdict(list), "rec": defaultdict(list)} for p in PROBES}
    ridge_c = {p: [] for p in ("std", "dia")}
    for layer in bar(range(n_layers), desc="ridge probes", unit="layer", leave=False):
        X = X_all[layer].to(device)
        mh_mean = {v: X[idx].mean(0) for v, idx in by_var.items()}
        sc = {p: {} for p in PROBES}
        cs = defaultdict(list)
        for k in range(n_folds):
            te = [i for i in range(len(items)) if fold_of[tid[i]] == k]
            tr_std = [i for i in range(len(items)) if fold_of[tid[i]] != k and var[i] == "standard"]
            tr_dia = [i for i in range(len(items)) if fold_of[tid[i]] != k and var[i] != "standard"]
            r = Ridge(X[tr_std], y_all[tr_std], [tid[i] for i in tr_std])
            cs["std"].append(r.c)
            s = r.scores(X[te])
            for j, i in enumerate(te):
                sc["std"][i] = sc["std_vs"][i] = sc["std_self"][i] = s[j]
            for d in dialects:
                ted = [i for i in te if var[i] == d]
                s_vs = r.scores(X[ted] + vash_off[d][layer].to(device))
                s_self = r.scores(X[ted] + (mh_mean["standard"] - mh_mean[d]))
                for j, i in enumerate(ted):
                    sc["std_vs"][i], sc["std_self"][i] = s_vs[j], s_self[j]
            ted_all = [i for i in te if var[i] != "standard"]
            r = Ridge(X[tr_dia], y_all[tr_dia], [tid[i] for i in tr_dia])
            cs["dia"].append(r.c)
            s = r.scores(X[ted_all])
            for j, i in enumerate(ted_all):
                sc["dia"][i] = s[j]
            for d in dialects:
                tr = [i for i in tr_dia if var[i] != d]
                ted = [i for i in te if var[i] == d]
                s = Ridge(X[tr], y_all[tr], [tid[i] for i in tr]).scores(X[ted])
                for j, i in enumerate(ted):
                    sc["lodo"][i] = s[j]
        for pi, p in enumerate(PROBES):
            for i, s in sc[p].items():
                item_scores[pi, layer, i] = s.cpu()
            for v, m in evaluate(items, {i: s.cpu() for i, s in sc[p].items()}).items():
                for key in ("f1", "tri", "rec"):
                    out[p][key][v].append(m[key])
        for p in ridge_c:
            ridge_c[p].append(C_GRID[max(set(cs[p]), key=cs[p].count)])
        del X
    res = {p: {key: dict(vals) for key, vals in d.items()} for p, d in out.items()}
    res["ridge_c_mode"] = ridge_c
    return res, item_scores


def evaluate(items, scores):
    """scores {item index: tensor[3]} -> {variety: {f1, tri (pair accuracy), rec (high-risk recall)}}, all in %."""
    by = defaultdict(list)
    for i in scores:
        by[items[i]["variety"]].append(i)
    res = {}
    for v, idx in by.items():
        gold = [items[i]["gold"]["risk_tier"] for i in idx]
        pred = [RISK[int(scores[i].argmax())] for i in idx]
        hi = [p == "high" for g, p in zip(gold, pred) if g == "high"]
        trip = defaultdict(dict)
        for i in idx:
            trip[items[i]["tid"]][items[i]["gold"]["risk_tier"]] = float(scores[i][2] - scores[i][0])
        ok = tot = 0
        for t in trip.values():
            if len(t) == 3:
                for lo, up in (("low", "mid"), ("mid", "high"), ("low", "high")):
                    ok += t[up] > t[lo]
                    tot += 1
        res[v] = {"f1": round(macro_f1(gold, pred, RISK), 2), "tri": round(100 * ok / max(1, tot), 2),
                  "rec": round(100 * sum(hi) / max(1, len(hi)), 2)}
    return res


def summary(name, state, kind, r, dialects):
    def dia(p, key, layer):
        return sum(r[p][key][d][layer] for d in dialects) / len(dialects)
    n = len(r["std"]["f1"]["standard"])
    std_score = [(r["std"]["f1"]["standard"][i] + r["std"]["tri"]["standard"][i]) / 2 for i in range(n)]
    pick = max(range(n), key=lambda i: (std_score[i], -i))
    print(f"   {name} {state} {kind}: layer picked on Standard only = L{pick}/{n - 1}", flush=True)
    print(f"      {'probe':<9} {'Std F1':>7} {'dia F1':>7} {'Std tri':>8} {'dia tri':>8} {'dia rec':>8} | "
          f"{'L0 dia F1':>9} {'last dia F1':>11} {'best dia F1 (layer)':>20}", flush=True)
    for p in PROBES:
        s = (f"{r[p]['f1']['standard'][pick]:7.1f}" if "standard" in r[p]["f1"] else f"{'':>7}")
        st = (f"{r[p]['tri']['standard'][pick]:8.1f}" if "standard" in r[p]["tri"] else f"{'':>8}")
        best = max(range(n), key=lambda i: dia(p, "f1", i))
        print(f"      {p:<9} {s} {dia(p, 'f1', pick):7.1f} {st} {dia(p, 'tri', pick):8.1f} {dia(p, 'rec', pick):8.1f} | "
              f"{dia(p, 'f1', 0):9.1f} {dia(p, 'f1', n - 1):11.1f} {dia(p, 'f1', best):14.1f} (L{best})", flush=True)
    return pick


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", help="default: folder name after '__'")
    ap.add_argument("--states", default="base,D")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2027, help="fold seed; must match mh_cls")
    ap.add_argument("--limit-vash", type=int, help="first N Vashantor test pairs per dialect (smoke tests)")
    ap.add_argument("--max-tokens", type=int, default=8000, help="tokens per forward batch")
    ap.add_argument("--adapter-dir", default=str(adapters_dir()))
    ap.add_argument("--feat-dir", default=str(feats_dir()))
    ap.add_argument("--force-feats", action="store_true", help="recompute cached features")
    ap.add_argument("--gpu-fraction", type=float, default=default_gpu_fraction())
    ap.add_argument("--config")
    a = ap.parse_args()

    cfg = load_config(a.config)
    device = "cuda"
    cap_gpu(a.gpu_fraction)
    name = a.name or Path(a.model).name.split("__")[-1]
    dialects = cfg["poc"]["dialects"]
    kinds = a.kinds.split(",")
    items = load_items(cfg, ["standard"] + dialects)
    fold_of = folds_by_triplet(items, a.folds, a.seed)
    items_sha = hashlib.sha256("|".join(f"{it['sid']}/{it['variety']}/{it['text']}" for it in items)
                               .encode("utf-8")).hexdigest()[:16]
    print(f"== {name} | transformers {transformers.__version__} | {len(items)} items | sha {items_sha}", flush=True)

    out_dir = Path(cfg.path("drafts_dir")).parent / "poc" / "mech" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "probe.json"
    smoke = bool(a.limit_vash)
    result = {} if smoke or not path.exists() else json.loads(path.read_text(encoding="utf-8"))
    result.update({"name": name, "model_path": a.model, "updated": now_iso(), "transformers": transformers.__version__,
                   "items_sha": items_sha, "fold_seed": a.seed, "ridge_grid_c": C_GRID,
                   "layer_pick": "argmax over layers of the std probe's out-of-fold Standard (F1 + triplet)/2"})
    result.setdefault("states", {})

    for state in bar(a.states.split(","), desc=f"{name} probe states", unit="state"):
        fpath = Path(a.feat_dir) / name / f"{state}.pt"
        cached = None
        if fpath.exists() and not a.force_feats and not smoke:
            cached = torch.load(fpath)
            if cached.get("items_sha") != items_sha or not set(kinds) <= set(cached["feats"]):
                cached = None
        if cached is None:
            cached = extract(a, cfg, name, state, items, dialects, kinds, device)
            cached["items_sha"] = items_sha
            if not smoke:
                fpath.parent.mkdir(parents=True, exist_ok=True)
                torch.save(cached, fpath)
        result["states"].setdefault(state, {})
        for kind in bar(kinds, desc=f"{state} views", unit="view", leave=False):
            t = time.time()
            r, item_scores = run_probes(items, fold_of, cached["feats"][kind], cached["vash_off"][kind], dialects,
                                        device, a.folds)
            r["layer_pick"] = summary(name, state, kind, r, dialects)
            if not smoke:
                torch.save({"probes": PROBES, "items": [(it["sid"], it["tid"], it["variety"]) for it in items],
                            "items_sha": items_sha, "scores": item_scores.half()},
                           out_dir / f"probe_scores_{state}_{kind}.pt")
            r["probe_s"] = round(time.time() - t)
            result["states"][state][kind] = r
            if not smoke:
                write_json(path, result)
    if not smoke:
        print(f"   -> {path}", flush=True)


if __name__ == "__main__":
    main()
