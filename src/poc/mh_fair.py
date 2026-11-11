"""Label-bias-free views of the POC results. No model runs: uses the option scores saved with every prediction.

    python -m src.poc.mh_fair            # -> reports/poc_mh_fair.md

Why: a small model that is not trained on the task often answers one label for everything (macro-F1 16.7 with
3 balanced classes). Plain F1 then measures which label the model leans to, not what it understood.

1. Calibrated risk tier ("batch calibration"): the model's lean is estimated as the mean probability it gives
   each risk label over all its test items (no gold labels used), per model x system x fold, and divided out
   before taking the argmax.
2. Triplet ranking: every situation exists at low, mid and high risk (a triplet). Riskiness of a message =
   log P(high) - log P(low). A pair passes if the riskier version gets the higher riskiness (3 pairs per
   triplet; chance 50%); a triplet passes if all 3 are in order (chance 1/6). A constant lean towards one label
   shifts every riskiness by the same amount, so it can neither pass nor fail this test. Triplets never cross
   folds, so the 3 messages of a triplet are always scored by the same adapter.
CIs: paired bootstrap over triplets (1000 resamples).
"""
import argparse
import math
import random
from collections import defaultdict
from pathlib import Path

from ..common import load_config, now_iso
from .mh_cls import FIELDS
from .mh_report import SYSTEMS, high_recall, load, macro_f1

RISK = FIELDS["risk_tier"]
ORDER = ["zeroshot", "vlora", "mlora", "vthenm", "cthenm", "mrerun", "mtrans", "dlora", "mix"]


def probs(r):
    sc = r["scores"]["risk_tier"]
    m = max(sc[o][0] for o in RISK)
    e = {o: math.exp(sc[o][0] - m) for o in RISK}
    z = sum(e.values())
    return {o: e[o] / z for o in RISK}


def calibrated(rs):
    """Rows with pred risk_tier replaced by the batch-calibrated argmax (prior per fold group, all varieties)."""
    groups = defaultdict(list)
    for r in rs:
        groups[r["fold"]].append(r)
    out = []
    for g in groups.values():
        P = [probs(r) for r in g]
        prior = {o: sum(p[o] for p in P) / len(P) for o in RISK}
        for r, p in zip(g, P):
            best = max(RISK, key=lambda o: math.log(p[o] + 1e-300) - math.log(prior[o]))
            out.append({**r, "pred": {**r["pred"], "risk_tier": best}})
    return out


def tier_f1(rs):
    return macro_f1([r["gold"]["risk_tier"] for r in rs], [r["pred"]["risk_tier"] for r in rs], RISK)


def std_dia(rs, dialects, metric):
    bv = defaultdict(list)
    for r in rs:
        bv[r["variety"]].append(r)
    return metric(bv["standard"]), sum(metric(bv[d]) for d in dialects) / len(dialects)


def triplets(rs, dialects):
    """-> {tid: {"std": (pair_acc, full), "dia": (mean pair_acc over dialects, mean full)}}"""
    by = defaultdict(dict)
    for r in rs:
        sc = r["scores"]["risk_tier"]
        by[(r["variety"], r["tid"])][r["gold"]["risk_tier"]] = sc["high"][0] - sc["low"][0]
    per = defaultdict(dict)
    for (v, t), d in by.items():
        if set(d) != set(RISK):
            continue
        pairs = [(d["high"], d["mid"]), (d["high"], d["low"]), (d["mid"], d["low"])]
        c = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs)
        per[t][v] = (c / 3, 1.0 if c == 3 else 0.0)
    out = {}
    for t, vs in per.items():
        if "standard" in vs and all(d in vs for d in dialects):
            out[t] = {"std": vs["standard"],
                      "dia": tuple(sum(vs[d][i] for d in dialects) / len(dialects) for i in range(2))}
    return out


def boot(diffs, n=1000, seed=2027):
    rng = random.Random(seed)
    k = len(diffs)
    bs = sorted(sum(rng.choice(diffs) for _ in range(k)) / k for _ in range(n))
    return sum(diffs) / k, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def fmt_ci(x):
    return f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"


def build(cfg):
    root = Path(cfg.path("drafts_dir")).parent / "poc" / "mh"
    dialects = cfg["poc"]["dialects"]
    models = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        rows, meta = load(d)
        models.append((d.name, rows, meta))
    models.sort(key=lambda m: m[2].get("params", 0))
    systems = [s for s in ORDER if any(rows.get(s) for _, rows, _ in models)]

    res = {}  # (model, system) -> dict
    for name, rows, _ in models:
        for s in systems:
            rs = rows.get(s)
            if not rs or (s not in ("zeroshot", "vlora") and {r["fold"] for r in rs} != set(range(5))):
                continue
            cal = calibrated(rs)
            tr = triplets(rs, dialects)
            res[(name, s)] = {"raw": std_dia(rs, dialects, tier_f1), "cal": std_dia(cal, dialects, tier_f1),
                              "hr_raw": std_dia(rs, dialects, high_recall), "hr_cal": std_dia(cal, dialects, high_recall),
                              "pair": (sum(v["std"][0] for v in tr.values()) / len(tr), sum(v["dia"][0] for v in tr.values()) / len(tr)),
                              "full": (sum(v["std"][1] for v in tr.values()) / len(tr), sum(v["dia"][1] for v in tr.values()) / len(tr)),
                              "tr": tr}

    L = ["# Label-bias-free view of the proof of concept", "",
         f"Generated {now_iso()} by `python -m src.poc.mh_fair` from the saved option scores (no new model runs).", "",
         "* **Calibrated F1**: each model's lean towards a risk label (mean probability over its own test items, "
         "no gold labels) is divided out before choosing the label. Chance = 33.3.",
         "* **Triplet test**: each situation exists at low, mid and high risk. Riskiness = log P(high) − log P(low). "
         "**Pairs in order**: share of the 3 pairs per triplet where the riskier message scores higher (chance 50). "
         "**Triplets fully in order**: all 3 in order (chance 16.7). A constant lean towards one label cannot pass or fail it.",
         "* Std = Standard; dia = mean of the 5 dialects. CIs: paired bootstrap over the 67 triplets.", "",
         "## Average over models", "",
         "| system | models | raw F1 Std / dia | calibrated F1 Std / dia | pairs in order Std / dia | triplets fully in order Std / dia |",
         "|---|---|---|---|---|---|"]
    for s in systems:
        rr = [res[(n, s)] for n, _, _ in models if (n, s) in res]
        if not rr:
            continue

        def avg(key, i):
            return sum(x[key][i] for x in rr) / len(rr)

        L.append(f"| {SYSTEMS.get(s, s)} | {len(rr)} | {avg('raw', 0):.1f} / {avg('raw', 1):.1f} | "
                 f"{avg('cal', 0):.1f} / {avg('cal', 1):.1f} | {100 * avg('pair', 0):.1f} / {100 * avg('pair', 1):.1f} | "
                 f"{100 * avg('full', 0):.1f} / {100 * avg('full', 1):.1f} |")

    L += ["", "## Per model: triplet test (pairs in order, Std / dia) and calibrated F1 (Std / dia)", "",
          "| model | " + " | ".join(SYSTEMS.get(s, s) for s in systems) + " |", "|---|" + "---|" * len(systems)]
    for name, _, _ in models:
        cells = []
        for s in systems:
            x = res.get((name, s))
            cells.append("–" if not x else f"{100 * x['pair'][0]:.0f} / {100 * x['pair'][1]:.0f} · F1 {x['cal'][0]:.0f} / {x['cal'][1]:.0f}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")

    def diff(name, a, b, side_a, side_b):
        ta, tb = res[(name, a)]["tr"], res[(name, b)]["tr"]
        tids = sorted(set(ta) & set(tb))
        return boot([ta[t][side_a][0] - tb[t][side_b][0] for t in tids])

    comps = [("D − zero-shot, dialect", "vlora", "zeroshot", "dia", "dia"),
             ("D − zero-shot, Standard", "vlora", "zeroshot", "std", "std"),
             ("M: Standard − dialect (the gap)", "mlora", "mlora", "std", "dia"),
             ("D→M − M, dialect", "vthenm", "mlora", "dia", "dia"),
             ("control→M − M, dialect", "cthenm", "mlora", "dia", "dia"),
             ("D→M − control→M, dialect", "vthenm", "cthenm", "dia", "dia"),
             ("M on D's translation − M on raw dialect", "mtrans", "mrerun", "dia", "dia")]
    comps = [c for c in comps if c[1] in systems and c[2] in systems]
    L += ["", "## Key comparisons on the triplet test (pairs in order, percentage points, 95% CI)", "",
          "| model | " + " | ".join(c[0] for c in comps) + " |", "|---|" + "---|" * len(comps)]
    tally = {c[0]: [0, 0, 0, []] for c in comps}  # above 0, below 0, n, points
    for name, _, _ in models:
        cells = []
        for label, a, b, sa, sb in comps:
            if (name, a) not in res or (name, b) not in res:
                cells.append("–")
                continue
            x = diff(name, a, b, sa, sb)
            t = tally[label]
            t[0] += x[1] > 0
            t[1] += x[2] < 0
            t[2] += 1
            t[3].append(x[0])
            cells.append(fmt_ci(x))
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += [""]
    for label, (up, down, n, pts) in tally.items():
        if n:
            L.append(f"* {label}: mean {100 * sum(pts) / n:+.1f}; CI above 0 in {up} of {n} models, below 0 in {down}.")
    L += translation_quality(cfg, root, [n for n, _, _ in models])
    out = cfg.path("reports_dir") / "poc_mh_fair.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out, "\n".join(L)


def translation_quality(cfg, root, names):
    """chrF++ against the Standard seed the dialect draft was made from: raw dialect draft vs D's translation."""
    import sacrebleu

    from ..common import read_jsonl
    from ..mt.textnorm import normalize
    from ..seeds import load_seeds

    seeds = {s["scenario_id"]: normalize(s["text"]) for s in load_seeds(cfg)}
    rows = []
    for n in names:
        f = root / n / "translations_vlora.jsonl"
        if not f.exists():
            continue
        tr = list(read_jsonl(f))
        ref = [[seeds[r["sid"]] for r in tr]]
        raw = sacrebleu.corpus_chrf([normalize(r["src"]) for r in tr], ref, word_order=2).score
        out = sacrebleu.corpus_chrf([normalize(r["tr"]) for r in tr], ref, word_order=2).score
        rows.append(f"| {n} | {raw:.1f} | {out:.1f} | {out - raw:+.1f} |")
    if not rows:
        return []
    return ["", "## D's translations: closer to the Standard original than the raw dialect?", "",
            "chrF++ against the Standard seed each dialect draft was made from (higher = closer to Standard).", "",
            "| model | raw dialect draft | D's translation | change |", "|---|---|---|---|"] + rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    a = ap.parse_args()
    out, text = build(load_config(a.config))
    print(text + f"\n-> {out}")


if __name__ == "__main__":
    main()
