"""Exploratory: is the dialect offset shared across dialects? Can an unseen dialect be shifted without its own data?
Run from the repo root:  python -m src.mech.extra.offsets Qwen3-1.7B [kind]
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
name = sys.argv[1]
kind = sys.argv[2] if len(sys.argv) > 2 else "pmean"
cfg = load_config(None)
dialects = cfg["poc"]["dialects"]
items = load_items(cfg, ["standard"] + dialects)
fold_of = folds_by_triplet(items, 5, 2027)
meta = json.loads((Path("data/poc/mech") / name / "probe.json").read_text(encoding="utf-8"))
layer = meta["states"]["base"][kind]["layer_pick"]
cache = torch.load(feats_dir() / name / "base.pt")
X = cache["feats"][kind][layer].double()
voff = {d: cache["vash_off"][kind][d][layer].double() for d in dialects}
var = [it["variety"] for it in items]
tid = [it["tid"] for it in items]
y = torch.tensor([RISK.index(it["gold"]["risk_tier"]) for it in items])
idx = {v: [i for i in range(len(items)) if var[i] == v] for v in ["standard"] + dialects}
mh_off = {d: X[idx["standard"]].mean(0) - X[idx[d]].mean(0) for d in dialects}

cos = torch.nn.functional.cosine_similarity
spread = X[idx["standard"]].std(0).norm()
print(f"{name} {kind} L{layer}: |offset| / Standard spread, cos(Vashantor offset, MH offset), and cos between dialects")
for d in dialects:
    print(f"  {d:<11} |vash| {voff[d].norm() / spread:.2f}  |mh| {mh_off[d].norm() / spread:.2f}  "
          f"cos(vash, mh) {cos(voff[d], mh_off[d], dim=0):.2f}  "
          + " ".join(f"{cos(voff[d], voff[e], dim=0):.2f}" for e in dialects))
avg = sum(voff.values()) / len(voff)
variants = {
    "none": {d: 0 * avg for d in dialects},
    "own Vashantor offset": voff,
    "mean of 5 offsets (no dialect ID)": {d: avg for d in dialects},
    "mean of the OTHER 4 (unseen dialect)": {d: sum(voff[e] for e in dialects if e != d) / 4 for d in dialects},
    "own MH self-centre": mh_off,
}
res = {v: {} for v in variants}
for k in range(5):
    tr = [i for i in idx["standard"] if fold_of[tid[i]] != k]
    r = Ridge(X[tr].float(), y[tr], [tid[i] for i in tr])
    for v, off in variants.items():
        for d in dialects:
            te = [i for i in idx[d] if fold_of[tid[i]] == k]
            for i, s in zip(te, r.scores((X[te] + off[d]).float())):
                res[v][i] = s
for v in variants:
    m = evaluate(items, res[v])
    f1 = sum(m[d]["f1"] for d in dialects) / 5
    rec = sum(m[d]["rec"] for d in dialects) / 5
    print(f"  {v:<38} dia F1 {f1:5.1f}  high-risk recall {rec:5.1f}   per dialect F1 "
          + " ".join(f"{m[d]['f1']:5.1f}" for d in dialects))
