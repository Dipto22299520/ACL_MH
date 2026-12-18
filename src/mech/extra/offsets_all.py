"""Exploratory: is the dialect offset shared across dialects? Can an unseen dialect be shifted without its own data?
Run from the repo root:  python <this file> Qwen3-1.7B [kind]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import torch  # noqa: E402

from src.common import feats_dir, load_config  # noqa: E402
from src.mech.probe import Ridge, evaluate  # noqa: E402
from src.poc.mh_cls import FIELDS, folds_by_triplet, load_items  # noqa: E402

RISK = FIELDS["risk_tier"]

from itertools import combinations
from src.poc.mh_report import load, tier_f1
from src.poc.mh_fair import std_dia
kind = sys.argv[1] if len(sys.argv) > 1 else "pmean"
cfg = load_config(None)
dialects = cfg["poc"]["dialects"]
items = load_items(cfg, ["standard"] + dialects)
fold_of = folds_by_triplet(items, 5, 2027)
var = [it["variety"] for it in items]
tid = [it["tid"] for it in items]
y = torch.tensor([RISK.index(it["gold"]["risk_tier"]) for it in items])
idx = {v: [i for i in range(len(items)) if var[i] == v] for v in ["standard"] + dialects}
cos = torch.nn.functional.cosine_similarity
print(f"view {kind}; layer picked on Standard only; F1 = mean dialect risk-tier macro-F1 of the Standard-trained probe")
print("| model | layer | cos between dialect offsets (mean, min) | cos(general-text, MH offset) | |offset|/spread | none | own offset | mean of 5 | other 4 (unseen) | self-centre | M dia F1 (gap) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for pj in sorted(Path("data/poc/mech").glob("*/probe.json")):
    name = pj.parent.name
    fp = feats_dir() / name / "base.pt"
    if not fp.exists():
        continue
    meta = json.loads(pj.read_text(encoding="utf-8"))
    layer = meta["states"]["base"][kind]["layer_pick"]
    cache = torch.load(fp)
    X = cache["feats"][kind][layer].double()
    voff = {d: cache["vash_off"][kind][d][layer].double() for d in dialects}
    del cache
    mh_off = {d: X[idx["standard"]].mean(0) - X[idx[d]].mean(0) for d in dialects}
    spread = X[idx["standard"]].std(0).norm()
    pc = [cos(voff[a], voff[b], dim=0).item() for a, b in combinations(dialects, 2)]
    vm = sum(cos(voff[d], mh_off[d], dim=0).item() for d in dialects) / 5
    mag = sum((voff[d].norm() / spread).item() for d in dialects) / 5
    avg = sum(voff.values()) / 5
    variants = {"none": {d: 0 * avg for d in dialects}, "own": voff, "mean5": {d: avg for d in dialects},
                "other4": {d: sum(voff[e] for e in dialects if e != d) / 4 for d in dialects}, "self": mh_off}
    res = {v: {} for v in variants}
    for k in range(5):
        tr = [i for i in idx["standard"] if fold_of[tid[i]] != k]
        r = Ridge(X[tr].float(), y[tr], [tid[i] for i in tr])
        for v, off in variants.items():
            for d in dialects:
                te = [i for i in idx[d] if fold_of[tid[i]] == k]
                for i, s in zip(te, r.scores((X[te] + off[d]).float())):
                    res[v][i] = s
    f1 = {}
    for v in variants:
        m = evaluate(items, res[v])
        f1[v] = sum(m[d]["f1"] for d in dialects) / 5
    rows, _ = load(Path("data/poc/mh") / name)
    ms = std_dia(rows["mlora"], dialects, tier_f1) if rows.get("mlora") else (float("nan"),) * 2
    print(f"| {name} | {layer} | {sum(pc)/len(pc):.2f}, {min(pc):.2f} | {vm:.2f} | {mag:.2f} | {f1['none']:.1f} | {f1['own']:.1f} | "
          f"{f1['mean5']:.1f} | {f1['other4']:.1f} | {f1['self']:.1f} | {ms[1]:.1f} ({ms[0]-ms[1]:.1f}) |", flush=True)
