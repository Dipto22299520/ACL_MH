"""Cue x context swap: is the dialect ranking gap in the dialect CUE phrases or in the dialect CONTEXT around them?

Every seed marks its risk cues (cue_spans); every Gemini dialect draft gives the dialect version of the same cues in the
same order (cue_spans_dialect). Cells, per scenario and dialect:
  SS        Standard text (Standard context, Standard cues)            = the original seed
  DD:<d>    dialect draft (dialect context, dialect cues)                = the original draft
  SD:<d>    Standard text with each cue replaced by its dialect version  (Standard context, dialect cues)
  DS:<d>    dialect draft with each cue replaced by its Standard version (dialect context, Standard cues)
  S0        Standard text with the cues deleted
  D0:<d>    dialect draft with the cues deleted
A (triplet, dialect) is kept only if all 3 risk versions can be swapped (every cue found verbatim, no overlaps), so all
cells are scored on the same triplets.

    python -m src.mech.swap build                     # -> data/poc/mech/swap/items.jsonl
    python -m src.mech.swap probe --model D:/models/Qwen__Qwen3-1.7B   # frozen Standard-trained probe on every cell
    python -m src.mech.swap report --models A,B [--readers probe,mlora,vthenm]
The fine-tuned readers score the same file through mh_cls:  python -m src.poc.mh_cls ... --systems mlora --extra swap
"""
import os
import sys
from pathlib import Path

_PYLIBS = Path(__file__).resolve().parents[2] / os.environ.get("POC_PYLIBS", ".pylibs")
if _PYLIBS.exists():
    sys.path.insert(0, str(_PYLIBS))
sys.modules.setdefault("kernels", None)

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402

from ..common import cap_gpu, default_gpu_fraction, feats_dir, load_config, now_iso, read_jsonl, write_json, write_jsonl  # noqa: E402

CELLS = ["SS", "DD", "SD", "DS", "S0", "D0"]
PUNCT = "।,?!;:"


def spans(text, cues):
    """Start/end of each cue (first occurrence, searched left to right); None if one is missing or they overlap."""
    out, pos = [], 0
    for c in cues:
        i = text.find(c, pos)
        if i < 0:
            i = text.find(c)  # cues are usually in reading order; fall back to anywhere
        if i < 0:
            return None
        out.append((i, i + len(c)))
        pos = i + len(c)
    s = sorted(out)
    if any(a[1] > b[0] for a, b in zip(s, s[1:])):
        return None
    return out


def replace(text, sp, new):
    """Replace span sp[i] with new[i] ('' deletes)."""
    res, last = [], 0
    for (a, b), n in sorted(zip(sp, new)):
        res += [text[last:a], n]
        last = b
    res.append(text[last:])
    return "".join(res)


def tidy(text):
    """Clean what a deletion leaves behind: doubled spaces, space before punctuation, punctuation runs."""
    t = re.sub(r"\s+", " ", text)
    t = re.sub(rf"\s+([{PUNCT}])", r"\1", t)

    def strongest(m):  # a run like ",।" or "।।" becomes its sentence-ending mark, else its first mark
        run = re.sub(r"\s", "", m.group(0))
        end = [c for c in run if c in "।?!"]
        return (end[-1] if end else run[0]) + (" " if m.group(0)[-1].isspace() else "")
    t = re.sub(rf"[{PUNCT}](?:\s*[{PUNCT}])+\s?", strongest, t)
    t = re.sub(rf"^[\s{PUNCT}]+", "", t)
    return t.strip()


def build(cfg):
    from ..poc.mh_cls import FIELDS
    from ..seeds import load_seeds
    seeds = {s["scenario_id"]: s for s in load_seeds(cfg)}
    drafts = {(r["scenario_id"], r["dialect"]): r for r in read_jsonl(cfg.path("drafts_dir") / "poc" / "v1" / "drafts.jsonl")}
    dialects = cfg["poc"]["dialects"]
    rows, why = {}, Counter()
    for (sid, d), r in drafts.items():
        s = seeds[sid]
        sc, dc = s["cue_spans"], r["cue_spans_dialect"]
        if len(sc) != len(dc) or not sc:
            why["cue count differs"] += 1
            continue
        ssp, dsp = spans(s["text"], sc), spans(r["text_bn_dialect"], dc)
        if ssp is None or dsp is None:
            why["cue not found or overlapping"] += 1
            continue
        rows[(sid, d)] = {"SD": replace(s["text"], ssp, dc), "DS": replace(r["text_bn_dialect"], dsp, sc),
                          "D0": tidy(replace(r["text_bn_dialect"], dsp, [""] * len(dsp))), "DD": r["text_bn_dialect"]}
    by_triplet = defaultdict(list)
    for s in seeds.values():
        by_triplet[s["triplet_id"]].append(s["scenario_id"])
    items, kept = [], Counter()
    for tid, sids in sorted(by_triplet.items()):
        for d in dialects:
            if not all((sid, d) in rows for sid in sids):
                why[f"triplet dropped for {d}"] += 1
                continue
            kept[d] += 1
            for sid in sids:
                for cell in ("DD", "SD", "DS", "D0"):
                    items.append({"sid": sid, "tid": tid, "variety": f"{cell}:{d}", "cell": cell, "dialect": d,
                                  "text": rows[(sid, d)][cell]})
        for sid in sids:
            s = seeds[sid]
            items.append({"sid": sid, "tid": tid, "variety": "SS", "cell": "SS", "dialect": None, "text": s["text"]})
            items.append({"sid": sid, "tid": tid, "variety": "S0", "cell": "S0", "dialect": None,
                          "text": tidy(replace(s["text"], spans(s["text"], s["cue_spans"]), [""] * len(s["cue_spans"])))})
    for it in items:
        it["gold"] = {f: seeds[it["sid"]]["labels"][f] for f in FIELDS}
    out = Path(cfg.path("drafts_dir")).parent / "poc" / "mech" / "swap"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "items.jsonl", items)
    cue_share = [sum(len(c) for c in s["cue_spans"]) / len(s["text"]) for s in seeds.values()]
    write_json(out / "build.json", {"created": now_iso(), "n_items": len(items), "triplets_kept_per_dialect": kept,
                                    "dropped": why, "cells": Counter(it["cell"] for it in items),
                                    "mean_cue_share_of_standard_text": round(sum(cue_share) / len(cue_share), 3)})
    print(f"{len(items)} items | triplets kept per dialect {dict(kept)} | dropped {dict(why)}")
    print(f"cells {dict(Counter(it['cell'] for it in items))} -> {out / 'items.jsonl'}")
    return items


def swap_path(cfg):
    return Path(cfg.path("drafts_dir")).parent / "poc" / "mech" / "swap" / "items.jsonl"


def probe(cfg, a):
    """Frozen base model; ridge probes trained on the ORIGINAL items (same folds and layer as src.mech.probe) score
    every swap cell. Readers: probe_std (trained on Standard), probe_dia (trained on the 5 dialects)."""
    import hashlib

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from . import probe as P
    from ..poc.mh_cls import FIELDS, Fmt, folds_by_triplet, load_items
    risk = FIELDS["risk_tier"]
    cap_gpu(a.gpu_fraction)
    name = Path(a.model).name.split("__")[-1]
    dialects = cfg["poc"]["dialects"]
    items = load_items(cfg, ["standard"] + dialects)
    fold_of = folds_by_triplet(items, 5, 2027)
    # any extra item set can be scored the same way (--items data/gold/items.jsonl --tag gold); default = swap set
    swap = read_jsonl(Path(a.items) if a.items else swap_path(cfg))
    tag = a.tag or (Path(a.items).parent.name if a.items else "swap")
    assert swap, "no items to score"
    mech = Path(cfg.path("drafts_dir")).parent / "poc" / "mech" / name
    layer = json.loads((mech / "probe.json").read_text(encoding="utf-8"))["states"]["base"][a.kind]["layer_pick"]
    fpath = Path(a.feat_dir) / name / f"{tag}_base_{a.kind}.pt"
    sha = hashlib.sha256("|".join(it["variety"] + it["text"] for it in swap).encode("utf-8")).hexdigest()[:16]
    cached = torch.load(fpath) if fpath.exists() else None
    if cached is None or cached["sha"] != sha:
        tok = AutoTokenizer.from_pretrained(a.model)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        attn = "eager" if "gemma" in a.model.lower() or "tiger" in a.model.lower() else "sdpa"
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation=attn)
        model = model.to("cuda").eval()
        body = model.get_decoder() if hasattr(model, "get_decoder") else model.model
        feats = P.all_kinds(body, tok, Fmt(tok), [it["text"] for it in swap], pad, "cuda", a.max_tokens, [a.kind])[a.kind]
        del model, body
        torch.cuda.empty_cache()
        cached = {"sha": sha, "feats": feats.half()}
        fpath.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cached, fpath)
    Xs = cached["feats"][layer].float().to("cuda")
    X = torch.load(Path(a.feat_dir) / name / "base.pt")["feats"][a.kind][layer].to("cuda")
    y = torch.tensor([risk.index(it["gold"]["risk_tier"]) for it in items], device="cuda")
    readers = {"probe_std": lambda v: v == "standard", "probe_dia": lambda v: v != "standard"}
    rows = []
    from ..progress import bar
    for k in bar(range(5), desc=f"{name} {tag} probe folds", unit="fold"):
        te = [j for j, it in enumerate(swap) if fold_of[it["tid"]] == k]
        for reader, keep in readers.items():
            tr = [i for i, it in enumerate(items) if fold_of[it["tid"]] != k and keep(it["variety"])]
            sc = P.Ridge(X[tr], y[tr], [items[i]["tid"] for i in tr]).scores(Xs[te]).cpu()
            for j, s in zip(te, sc):
                it = swap[j]
                rows.append({"system": reader, "fold": k, "sid": it["sid"], "tid": it["tid"], "variety": it["variety"],
                             "gold": it["gold"], "pred": {"risk_tier": risk[int(s.argmax())]},
                             "scores": {"risk_tier": {o: [float(s[i])] for i, o in enumerate(risk)}}})
    out = mech / f"{tag}_probe_{a.kind}.jsonl"
    write_jsonl(out, rows)
    print(f"   {name}: probes at L{layer} scored {len(swap)} {tag} items -> {out}", flush=True)


def reader_rows(cfg, name, reader, kind, tag="swap", mh_root=None):
    """Rows of one reader on an extra item set: frozen probes from mech/<name>/<tag>_probe_<kind>.jsonl, fine-tuned
    systems from <mh_root>/<name>/extra/<tag>_<system>_f*.jsonl (all 5 folds needed)."""
    root = Path(cfg.path("drafts_dir")).parent / "poc"
    if reader.startswith("probe"):
        p = root / "mech" / name / f"{tag}_probe_{kind}.jsonl"
        return [r for r in read_jsonl(p) if r["system"] == reader] if p.exists() else []
    fs = sorted((Path(mh_root or root / "mh") / name / "extra").glob(f"{tag}_{reader}_f*.jsonl"))
    return [r for f in fs for r in read_jsonl(f)] if len(fs) == 5 else []


def units(rows):
    """-> {(tid, dialect): {cell: triplet pair accuracy}}; SS and S0 are shared by the dialects of a triplet."""
    tier = {r["sid"]: r["gold"]["risk_tier"] for r in rows}
    trip = defaultdict(lambda: defaultdict(dict))  # tid -> variety -> tier -> riskiness
    for r in rows:
        sc = r["scores"]["risk_tier"]
        trip[r["tid"]][r["variety"]][tier[r["sid"]]] = sc["high"][0] - sc["low"][0]

    def acc(d):
        if len(d) != 3:
            return None
        pairs = [(d["mid"], d["low"]), (d["high"], d["mid"]), (d["high"], d["low"])]
        return sum(1.0 if x > y else 0.5 if x == y else 0.0 for x, y in pairs) / 3

    out = {}
    for tid, vs in trip.items():
        for v in vs:
            if not v.startswith("DD:"):
                continue
            d = v.split(":")[1]
            u = {c: acc(vs.get(f"{c}:{d}", {})) for c in ("DD", "SD", "DS", "D0")}
            u["SS"], u["S0"] = acc(vs.get("SS", {})), acc(vs.get("S0", {}))
            if all(x is not None for x in u.values()):
                out[(tid, d)] = u
    return out


CONTRASTS = {"gap SS−DD": lambda u: u["SS"] - u["DD"],
             "Std cues into dialect DS−DD": lambda u: u["DS"] - u["DD"],
             "Std context around dialect cues SD−DD": lambda u: u["SD"] - u["DD"],
             "interaction SS−SD−DS+DD": lambda u: u["SS"] - u["SD"] - u["DS"] + u["DD"],
             "cue deletion Std SS−S0": lambda u: u["SS"] - u["S0"],
             "cue deletion dialect DD−D0": lambda u: u["DD"] - u["D0"]}


def report(cfg, a):
    from ..poc.mh_cls import FIELDS
    from ..poc.mh_report import macro_f1
    risk = FIELDS["risk_tier"]
    n_boot = 1000
    L = ["# Cue × context swap", "", f"Generated {now_iso()} by `python -m src.mech.swap report`.", "",
         "Triplet pair accuracy (chance 50) per cell, averaged over (triplet, dialect) units. Δ = paired difference with "
         f"a 95% CI from {n_boot} bootstrap resamples of triplets. SS Standard text; DD dialect draft; SD Standard context "
         "+ dialect cues; DS dialect context + Standard cues; S0 / D0 cues deleted. F1 = risk-tier macro-F1 pooled over "
         "dialects, no recalibration.", ""]
    for name in a.models.split(","):
        L += [f"## {name}", "", "| reader | units | SS | DD | SD | DS | S0 | D0 | F1 SS / DD / SD / DS |",
              "|---|---|---|---|---|---|---|---|---|"]
        cis = []
        for reader in a.readers.split(","):
            rows = reader_rows(cfg, name, reader, a.kind)
            if not rows:
                L.append(f"| {reader} | not run | | | | | | | |")
                continue
            u = units(rows)
            mean = {c: 100 * sum(x[c] for x in u.values()) / len(u) for c in CELLS}
            f1 = {}
            for c in ("SS", "DD", "SD", "DS"):
                rs = [r for r in rows if r["variety"].split(":")[0] == c]
                f1[c] = macro_f1([r["gold"]["risk_tier"] for r in rs], [r["pred"]["risk_tier"] for r in rs], risk)
            L.append(f"| {reader} | {len(u)} | " + " | ".join(f"{mean[c]:.1f}" for c in CELLS) + " | "
                     + " / ".join(f"{f1[c]:.1f}" for c in ("SS", "DD", "SD", "DS")) + " |")
            by_t = defaultdict(list)
            for (t, _), x in u.items():
                by_t[t].append(x)
            tids = sorted(by_t)
            rng = random.Random(2027)
            draws = [[x for t in (rng.choice(tids) for _ in tids) for x in by_t[t]] for _ in range(n_boot)]
            row = []
            for f in CONTRASTS.values():
                est = 100 * sum(f(x) for x in u.values()) / len(u)
                bs = sorted(100 * sum(f(x) for x in xs) / len(xs) for xs in draws)
                lo, hi = bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot) - 1]
                star = "**" if lo > 0 or hi < 0 else ""
                row.append(f"{star}{est:+.1f}{star} [{lo:+.1f}, {hi:+.1f}]")
            cis.append(f"| {reader} | " + " | ".join(row) + " |")
        L += ["", "| reader | " + " | ".join(CONTRASTS) + " |", "|---|" + "---|" * len(CONTRASTS)] + cis + [""]
    out = Path("reports") / "mech_swap.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "probe", "report"])
    ap.add_argument("--model")
    ap.add_argument("--models")
    ap.add_argument("--readers", default="probe,mlora,vthenm")
    ap.add_argument("--kind", default="pmean")
    ap.add_argument("--items", help="probe: score this item file instead of the swap set (e.g. data/gold/items.jsonl)")
    ap.add_argument("--tag", help="probe: output tag (default: the item file's folder name, or 'swap')")
    ap.add_argument("--feat-dir", default=str(feats_dir()))
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--gpu-fraction", type=float, default=default_gpu_fraction())
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.cmd == "build":
        build(cfg)
    elif a.cmd == "probe":
        probe(cfg, a)
    else:
        report(cfg, a)


if __name__ == "__main__":
    main()
