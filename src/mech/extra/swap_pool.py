"""Pool the cue x context swap over models: per-model contrast means, cross-model mean, triplet bootstrap (same
triplet resample for every model). Also checks cue share of text in Standard vs dialect (deletion fairness)."""
import random, sys, statistics as st
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from src.common import load_config, read_jsonl
from src.mech.swap import reader_rows, units, CONTRASTS

cfg = load_config(None)
C = dict(CONTRASTS)
C["context-only gap S0−D0"] = lambda u: u["S0"] - u["D0"]
models = sorted(p.parent.name for p in Path("data/poc/mech").glob("*/swap_probe_pmean.jsonl"))
for reader in ["probe_std", "probe_dia", "mlora", "vthenm"]:
    per = {}
    for m in models:
        rows = reader_rows(cfg, m, reader, "pmean")
        if rows:
            per[m] = units(rows)
    if not per:
        continue
    tids = sorted({t for u in per.values() for (t, d) in u})
    rng = random.Random(2027)
    print(f"\n{reader}: {len(per)} models")
    for name, f in C.items():
        def stat(sample):
            vals = []
            for m, u in per.items():
                by = defaultdict(list)
                for (t, d), x in u.items():
                    by[t].append(f(x))
                vals.append(st.mean(v for t in sample for v in by.get(t, [])))
            return st.mean(vals), vals
        point, vals = stat(tids)
        boots = sorted(stat([rng.choice(tids) for _ in tids])[0] for _ in range(500))
        npos = sum(v > 0 for v in vals)
        print(f"  {name:<40} {100*point:+5.1f} [{100*boots[12]:+5.1f}, {100*boots[487]:+5.1f}]  "
              f"models>0 {npos}/{len(vals)}  range {100*min(vals):+.1f}..{100*max(vals):+.1f}")

# cue share of text: (len(full) - len(cues deleted)) / len(full)
items = read_jsonl("data/poc/mech/swap/items.jsonl")
txt = {(it["sid"], it["variety"]): it["text"] for it in items}
sh = defaultdict(list)
for (sid, v), t in txt.items():
    if v == "SS":
        sh["standard"].append(1 - len(txt[(sid, "S0")]) / len(t))
    elif v.startswith("DD:"):
        d = v.split(":")[1]
        sh["dialect"].append(1 - len(txt[(sid, "D0:" + d)]) / len(t))
        sh[d].append(sh["dialect"][-1])
print("\ncue share of characters (1 - len(deleted)/len(full)):")
for k, v in sh.items():
    print(f"  {k:<11} mean {st.mean(v):.3f} median {st.median(v):.3f} n {len(v)}")
