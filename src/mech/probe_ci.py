"""Paired bootstrap (over triplets) of frozen-probe readers against the fine-tuned classifiers.

    python -m src.mech.probe_ci --models Qwen3-1.7B,gemma-2-2b-it,Llama-3.2-3B-Instruct
Uses probe_scores_<state>_<kind>.pt at the layer probe.json picked on Standard only, and preds of mh_cls.
Every comparison is on the same items; resampling whole triplets keeps the 3 risk versions and 6 varieties together.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch

from ..common import load_config
from ..poc.mh_cls import FIELDS
from ..poc.mh_report import load, macro_f1

RISK = FIELDS["risk_tier"]


def probe_rows(mech_dir, state, kind, probe):
    meta = json.loads((mech_dir / "probe.json").read_text(encoding="utf-8"))
    k = meta["states"][state][kind]["layer_pick"]
    d = torch.load(mech_dir / f"probe_scores_{state}_{kind}.pt")
    pi = d["probes"].index(probe)
    out = {}
    for (sid, tid, var), s in zip(d["items"], d["scores"][pi, k].float()):
        if not torch.isnan(s).any():
            out[(sid, var)] = {"tid": tid, "pred": RISK[int(s.argmax())], "risk": float(s[2] - s[0])}
    return out, k


def clf_rows(rows):
    return {(r["sid"], r["variety"]): {"tid": r["tid"], "pred": r["pred"]["risk_tier"],
                                       "risk": r["scores"]["risk_tier"]["high"][0] - r["scores"]["risk_tier"]["low"][0]}
            for r in rows}


def metrics(sys_rows, gold, tids, dialects):
    """-> {std_f1, dia_f1, gap, dia_rec, dia_tri} on the (possibly repeated) triplets in tids."""
    by = defaultdict(lambda: ([], [], []))  # variety -> gold, pred, risk-per-triplet dicts
    trip = defaultdict(lambda: defaultdict(dict))
    for rep, t in enumerate(tids):
        for (sid, var) in gold["by_tid"][t]:
            r = sys_rows.get((sid, var))
            if r is None:
                continue
            g = gold["tier"][sid]
            by[var][0].append(g)
            by[var][1].append(r["pred"])
            trip[var][(rep, t)][g] = r["risk"]

    def tri(v):
        ok = tot = 0
        for d in trip[v].values():
            if len(d) == 3:
                for lo, up in (("low", "mid"), ("mid", "high"), ("low", "high")):
                    ok += 1.0 if d[up] > d[lo] else 0.5 if d[up] == d[lo] else 0.0
                    tot += 1
        return 100 * ok / max(1, tot)

    def rec(v):
        h = [p == "high" for g, p in zip(by[v][0], by[v][1]) if g == "high"]
        return 100 * sum(h) / max(1, len(h))

    std = macro_f1(by["standard"][0], by["standard"][1], RISK)
    dia = sum(macro_f1(by[d][0], by[d][1], RISK) for d in dialects) / len(dialects)
    return {"std_f1": std, "dia_f1": dia, "gap": std - dia, "dia_rec": sum(rec(d) for d in dialects) / len(dialects),
            "dia_tri": sum(tri(d) for d in dialects) / len(dialects)}


def compare(a_rows, b_rows, gold, dialects, n=1000, seed=2027):
    tids = sorted(gold["by_tid"])
    base = {k: metrics(a_rows, gold, tids, dialects)[k] - v for k, v in metrics(b_rows, gold, tids, dialects).items()}
    rng = random.Random(seed)
    draws = defaultdict(list)
    for _ in range(n):
        s = [rng.choice(tids) for _ in tids]
        ma, mb = metrics(a_rows, gold, s, dialects), metrics(b_rows, gold, s, dialects)
        for k in ma:
            draws[k].append(ma[k] - mb[k])
    return {k: (base[k], sorted(v)[int(0.025 * n)], sorted(v)[int(0.975 * n) - 1]) for k, v in draws.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--kind", default="pmean")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    dialects = cfg["poc"]["dialects"]
    root = Path(cfg.path("drafts_dir")).parent / "poc"
    pairs = [("base", "std", "mlora", "probe (Standard-trained) vs M"),
             ("base", "std_vs", "mlora", "probe + Vashantor shift vs M"),
             ("base", "std_self", "mlora", "probe + self-centre vs M"),
             ("base", "std_vs", "vthenm", "probe + Vashantor shift vs D→M"),
             ("D", "std", "vthenm", "probe on D state vs D→M")]
    keys = [("std_f1", "Std F1"), ("dia_f1", "dia F1"), ("gap", "gap (Std−dia)"), ("dia_rec", "dia high-risk recall"),
            ("dia_tri", "dia triplet")]
    print(f"Paired bootstrap over triplets ({a.n} resamples); feature view `{a.kind}`; A − B, 95% CI.\n")
    print("| model | comparison (A vs B) | " + " | ".join(lab for _, lab in keys) + " |")
    print("|---|---|" + "---|" * len(keys))
    for name in a.models.split(","):
        rows, _ = load(root / "mh" / name)
        gold = {"tier": {}, "by_tid": defaultdict(list)}
        for r in rows["mlora"]:
            gold["tier"][r["sid"]] = r["gold"]["risk_tier"]
            gold["by_tid"][r["tid"]].append((r["sid"], r["variety"]))
        for state, probe, system, label in pairs:
            try:
                pr, layer = probe_rows(root / "mech" / name, state, a.kind, probe)
            except (FileNotFoundError, KeyError):
                print(f"| {name} | {label} | not available |" + " |" * (len(keys) - 1))
                continue
            c = compare(pr, clf_rows(rows[system]), gold, dialects, a.n)
            cells = []
            for k, _ in keys:
                m, lo, hi = c[k]
                star = "**" if lo > 0 or hi < 0 else ""
                cells.append(f"{star}{m:+.1f}{star} [{lo:+.1f}, {hi:+.1f}]")
            print(f"| {name} | {label} (L{layer}) | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
