import json, sys
from pathlib import Path
from scipy.stats import spearmanr
import numpy as np, pandas as pd, statsmodels.formula.api as smf
sys.path.insert(0, ".")
from src.common import load_config
from src.poc.mh_report import load, tier_f1, high_recall
from src.poc.mh_fair import triplets
cfg = load_config(None); dias = cfg["poc"]["dialects"]
mech = Path("data/poc/mech"); mh = Path("data/poc/mh")
cells, models = [], []
for f in sorted(mech.glob("*/align.json")):
    A = json.loads(f.read_text(encoding="utf-8")); name = A["name"]; st = A["states"]
    if not all(s in st for s in ("base", "D", "copy")): continue
    rows, _ = load(mh / name)
    def by(sys_, v): return [r for r in rows[sys_] if r["variety"] == v]
    def tri(sys_):  # per-dialect triplet pair accuracy
        out = {}
        for d in dias:
            t = triplets([r for r in rows[sys_] if r["variety"] in ("standard", d)], [d])
            out[d] = np.mean([v["dia"][0] for v in t.values()])
        return out
    tM, tDM, tCM = tri("mlora"), tri("vthenm"), tri("cthenm")
    for d in dias:
        a = {s: st[s][d]["ret_c"] for s in ("base", "D", "copy")}
        n = len(a["base"]) - 1; up = range(n // 2, n + 1)
        cells.append(dict(model=name, dialect=d,
            base_last=a["base"][-1], base_up=np.mean([a["base"][i] for i in up]),
            dD_last=a["D"][-1] - a["base"][-1], dC_last=a["copy"][-1] - a["base"][-1],
            dD_up=np.mean([a["D"][i] - a["base"][i] for i in up]), dC_up=np.mean([a["copy"][i] - a["base"][i] for i in up]),
            gapM=tier_f1(by("mlora", "standard")) - tier_f1(by("mlora", d)),
            f1_DM=tier_f1(by("vthenm", d)) - tier_f1(by("mlora", d)), f1_CM=tier_f1(by("cthenm", d)) - tier_f1(by("mlora", d)),
            tri_DM=100 * (tDM[d] - tM[d]), tri_CM=100 * (tCM[d] - tM[d]), triM_dia=100 * tM[d]))
df = pd.DataFrame(cells)
print(f"models: {df.model.nunique()}  cells: {len(df)}")
m = df.groupby("model").mean(numeric_only=True)
print("\n== across models (mean over dialects), Spearman ==")
for x, y in [("dD_last", "f1_DM"), ("dD_up", "f1_DM"), ("dD_last", "tri_DM"), ("dD_up", "tri_DM"),
             ("dC_last", "f1_CM"), ("dC_up", "f1_CM"), ("dC_last", "tri_CM"), ("base_last", "gapM"), ("base_up", "gapM")]:
    r, p = spearmanr(m[x], m[y]); print(f"  {x:>9} vs {y:<7} rho {r:+.2f} p {p:.3f}")
print("\n== pooled D and copy changes (2 states x cells): does alignment change predict F1 change? ==")
long = pd.concat([df.assign(state="D", dA=df.dD_up, dF=df.f1_DM, dT=df.tri_DM),
                  df.assign(state="copy", dA=df.dC_up, dF=df.f1_CM, dT=df.tri_CM)])
for y in ["dF", "dT"]:
    full = smf.ols(f"{y} ~ C(model) + C(dialect) + dA", long).fit()
    print(f"  {y}: coef per +0.1 alignment {10*full.params['dA']:+.2f} (p {full.pvalues['dA']:.4f}), R2 {full.rsquared:.2f}")
print("\n== M's dialect gap vs base alignment, model and dialect as fixed effects ==")
for x in ["base_last", "base_up"]:
    b = smf.ols("gapM ~ C(model) + C(dialect)", df).fit(); f = smf.ols(f"gapM ~ C(model) + C(dialect) + {x}", df).fit()
    lr = 2 * (f.llf - b.llf)
    print(f"  {x}: coef per +0.1 {10*f.params[x]:+.2f} F1 (p {f.pvalues[x]:.3f}); LR {lr:.2f}")
print("\n== per model ==")
print(m[["base_last", "dD_up", "dC_up", "gapM", "f1_DM", "f1_CM", "tri_DM", "tri_CM"]].round(3).to_string())

print("\n== corrected: per state, cells, model + dialect fixed effects (effect per +0.10 alignment) ==")
for state, x, ys in [("D", "dD_up", ["f1_DM", "tri_DM"]), ("D", "dD_last", ["f1_DM", "tri_DM"]),
                     ("copy", "dC_up", ["f1_CM", "tri_CM"])]:
    for y in ys:
        b = smf.ols(f"{y} ~ C(model) + C(dialect)", df).fit(); f = smf.ols(f"{y} ~ C(model) + C(dialect) + {x}", df).fit()
        print(f"  {state:4} {x:>8} -> {y:<6}: {0.1*f.params[x]:+.2f} per +0.10 (p {f.pvalues[x]:.3f}), LR {2*(f.llf-b.llf):.2f}")
for x in ["base_last", "base_up"]:
    f = smf.ols(f"gapM ~ C(model) + C(dialect) + {x}", df).fit()
    print(f"  base {x:>9} -> gapM  : {0.1*f.params[x]:+.2f} F1 per +0.10 (p {f.pvalues[x]:.3f})")
print("\nrange of dD_up within models (sd over dialects):", df.groupby("model").dD_up.std().round(3).median())
