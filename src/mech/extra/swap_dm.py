"""Paired M minus D->M on each swap contrast, per model and pooled (triplet bootstrap)."""
import random, sys, statistics as st
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from src.common import load_config
from src.mech.swap import reader_rows, units, CONTRASTS
cfg = load_config(None)
C = dict(CONTRASTS); C["context-only gap S0−D0"] = lambda u: u["S0"] - u["D0"]
models = ["Qwen3-1.7B", "gemma-2-2b-it", "Llama-3.2-3B-Instruct"]
U = {m: (units(reader_rows(cfg, m, "mlora", "pmean")), units(reader_rows(cfg, m, "vthenm", "pmean"))) for m in models}
tids = sorted({t for a, b in U.values() for (t, d) in a})
for name, f in C.items():
    def per(sample, m):
        a, b = U[m]; by = defaultdict(list)
        for k in a:
            if k in b: by[k[0]].append(f(a[k]) - f(b[k]))
        return st.mean(v for t in sample for v in by.get(t, []))
    out = []
    for m in models + ["pooled"]:
        rng = random.Random(2027)
        g = (lambda s: st.mean(per(s, x) for x in models)) if m == "pooled" else (lambda s, m=m: per(s, m))
        bs = sorted(g([rng.choice(tids) for _ in tids]) for _ in range(500))
        out.append(f"{m.split('-')[0]} {100*g(tids):+.1f} [{100*bs[12]:+.1f},{100*bs[487]:+.1f}]")
    print(f"{name:<40} " + " | ".join(out))
