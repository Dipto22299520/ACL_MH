"""Cue dropout vs the plain recipe: the pre-registered test in reports/cuedrop_prereg.md -> reports/mech_cuedrop.md

    python -m src.mech.cuedrop --models Qwen3-1.7B,gemma-2-2b-it,Llama-3.2-3B-Instruct

Pairs: mlora_cd50 vs mlora, vthenm_cd50 vs vthenm (same folds, order and init; only the training texts differ).
Primary: dialect ranking gap = triplet pair accuracy on Standard − mean over the dialects (regular test items, natural
texts). Δ = cue dropout − plain, paired bootstrap over triplets (the same resample for every model); pooled = mean of
the per-model Δ. Success = pooled Δ ranking gap < 0 with the CI excluding 0, and pooled Δ Standard F1 ≥ −2.
Secondary: dialect F1, dialect high-risk recall, and the swap-set contrasts (src.mech.swap).
"""
import argparse
import random
from collections import defaultdict
from pathlib import Path

from ..common import load_config, now_iso, read_jsonl
from ..poc.mh_cls import FIELDS
from ..poc.mh_report import macro_f1
from .swap import CONTRASTS, reader_rows, units

RISK = FIELDS["risk_tier"]
PAIRS = [("mlora", "mlora_cd50"), ("vthenm", "vthenm_cd50")]
LABEL = {"mlora": "M", "mlora_cd50": "M + cue dropout", "vthenm": "D→M", "vthenm_cd50": "D→M + cue dropout"}
SWAP = dict(CONTRASTS)
SWAP["context-only gap S0−D0"] = lambda u: u["S0"] - u["D0"]


def regular_rows(mh_root, name, system):
    fs = [mh_root / name / f"preds_{system}_f{k}.jsonl" for k in range(5)]
    return [r for f in fs for r in read_jsonl(f)] if all(f.exists() for f in fs) else None


def prep(rows):
    """-> {variety: {tid: (golds, preds, triplet pair accuracy or None)}}"""
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        sc = r["scores"]["risk_tier"]
        by[r["variety"]][r["tid"]].append((r["gold"]["risk_tier"], r["pred"]["risk_tier"], sc["high"][0] - sc["low"][0]))
    out = defaultdict(dict)
    for v, ts in by.items():
        for t, xs in ts.items():
            risk = {g: s for g, _, s in xs}
            acc = None
            if len(risk) == 3:
                pairs = [("low", "mid"), ("mid", "high"), ("low", "high")]
                acc = sum(1.0 if risk[u] > risk[lo] else 0.5 if risk[u] == risk[lo] else 0.0 for lo, u in pairs) / 3
            out[v][t] = ([g for g, _, _ in xs], [p for _, p, _ in xs], acc)
    return out


def metrics(P, tids, dialects):
    def f1(v):
        g = [x for t in tids for x in P[v].get(t, ([], [], None))[0]]
        p = [x for t in tids for x in P[v].get(t, ([], [], None))[1]]
        return macro_f1(g, p, RISK)

    def rec(v):
        h = [p == "high" for t in tids for g, p in zip(*P[v].get(t, ([], [], None))[:2]) if g == "high"]
        return 100 * sum(h) / max(1, len(h))

    def tri(v):
        a = [P[v][t][2] for t in tids if t in P[v] and P[v][t][2] is not None]
        return 100 * sum(a) / max(1, len(a))
    st, dt = tri("standard"), sum(tri(d) for d in dialects) / len(dialects)
    sf, df = f1("standard"), sum(f1(d) for d in dialects) / len(dialects)
    return {"std_tri": st, "dia_tri": dt, "tri_gap": st - dt, "std_f1": sf, "dia_f1": df, "f1_gap": sf - df,
            "dia_rec": sum(rec(d) for d in dialects) / len(dialects)}


def swap_stats(U, tids):
    by = defaultdict(list)
    for (t, d), u in U.items():
        by[t].append(u)
    return {c: 100 * _mean([f(u) for t in tids for u in by.get(t, [])]) for c, f in SWAP.items()}


def _mean(x):
    return sum(x) / max(1, len(x))


def ci(draws):
    s = sorted(draws)
    return s[int(0.025 * len(s))], s[int(0.975 * len(s)) - 1]


def run(cfg, a):
    root = Path(cfg.path("drafts_dir")).parent / "poc"
    mh_root = Path(a.mh_root) if a.mh_root else root / "mh"
    dialects = cfg["poc"]["dialects"]
    models = a.models.split(",")
    L = ["# Cue dropout vs the plain recipe", "",
         f"Generated {now_iso()} by `python -m src.mech.cuedrop`. Pre-registration: reports/cuedrop_prereg.md "
         f"(written before any result). Δ = cue dropout − plain; 95% CI from {a.n_boot} paired bootstrap resamples of "
         "triplets (same resample for every model); pooled = mean of the per-model Δ. Ranking = triplet pair "
         "accuracy (chance 50). Success = pooled Δ ranking gap < 0 with CI excluding 0, and pooled Δ Standard F1 ≥ −2.",
         ""]
    for plain, cd in PAIRS:
        have = {}
        for m in models:
            rp, rc = regular_rows(mh_root, m, plain), regular_rows(mh_root, m, cd)
            if rp and rc:
                have[m] = (prep(rp), prep(rc))
        if not have:
            L += [f"## {LABEL[cd]} vs {LABEL[plain]}", "", "not run yet", ""]
            continue
        tids = sorted({t for Pp, _ in have.values() for t in Pp["standard"]})
        rng = random.Random(a.seed)
        samples = [[rng.choice(tids) for _ in tids] for _ in range(a.n_boot)]
        keys = ["tri_gap", "std_tri", "dia_tri", "std_f1", "dia_f1", "f1_gap", "dia_rec"]
        point, draws = {}, defaultdict(lambda: defaultdict(list))
        for m, (Pp, Pc) in have.items():
            mp, mc = metrics(Pp, tids, dialects), metrics(Pc, tids, dialects)
            point[m] = (mp, mc)
            for s in samples:
                bp, bc = metrics(Pp, s, dialects), metrics(Pc, s, dialects)
                for k in keys:
                    draws[m][k].append(bc[k] - bp[k])
        pooled = {k: [_mean([draws[m][k][i] for m in have]) for i in range(a.n_boot)] for k in keys}
        L += [f"## {LABEL[cd]} vs {LABEL[plain]} (regular test items, natural texts)", "",
              "| model | ranking Std / dia (plain → cd) | ranking gap plain → cd | Δ ranking gap | Δ Standard F1 | "
              "Δ dialect F1 | Δ dialect high-risk recall |", "|---|---|---|---|---|---|---|"]

        def cell(xs, pt):
            lo, hi = ci(xs)
            sig = lo > 0 or hi < 0
            s = f"{pt:+.1f} [{lo:+.1f}, {hi:+.1f}]"
            return f"**{s}**" if sig else s
        for m, (mp, mc) in point.items():
            L.append(f"| {m} | {mp['std_tri']:.1f} / {mp['dia_tri']:.1f} → {mc['std_tri']:.1f} / {mc['dia_tri']:.1f} | "
                     f"{mp['tri_gap']:+.1f} → {mc['tri_gap']:+.1f} | "
                     + " | ".join(cell(draws[m][k], mc[k] - mp[k]) for k in ["tri_gap", "std_f1", "dia_f1", "dia_rec"])
                     + " |")
        pp = {k: _mean([point[m][1][k] - point[m][0][k] for m in have]) for k in keys}
        L.append(f"| **pooled ({len(have)})** | | | " + " | ".join(cell(pooled[k], pp[k])
                                                                   for k in ["tri_gap", "std_f1", "dia_f1", "dia_rec"]) + " |")
        lo, hi = ci(pooled["tri_gap"])
        ok = hi < 0 and pp["std_f1"] >= -2
        L += ["", f"Pre-registered verdict: **{'success' if ok else 'not met'}** (pooled Δ ranking gap {pp['tri_gap']:+.1f} "
                  f"[{lo:+.1f}, {hi:+.1f}], pooled Δ Standard F1 {pp['std_f1']:+.1f}; "
                  f"{len(have)}/{len(models)} models).", ""]

        # swap set (secondary)
        sw = {}
        for m in have:
            up, uc = (units(reader_rows(cfg, m, plain, "pmean", mh_root=mh_root)),
                      units(reader_rows(cfg, m, cd, "pmean", mh_root=mh_root)))
            if up and uc:
                sw[m] = (up, uc)
        if sw:
            L += ["Swap set (secondary): contrast plain → cue dropout, Δ with 95% CI.", "",
                  "| contrast | " + " | ".join(sw) + " | pooled Δ |", "|---" * (len(sw) + 2) + "|"]
            sd = {m: [(swap_stats(up, s), swap_stats(uc, s)) for s in samples] for m, (up, uc) in sw.items()}
            for c in SWAP:
                row = [f"| {c}"]
                pts = []
                for m, (up, uc) in sw.items():
                    p0, p1 = swap_stats(up, tids)[c], swap_stats(uc, tids)[c]
                    pts.append(p1 - p0)
                    row.append(f"{p0:+.1f} → {p1:+.1f} ({cell([y[c] - x[c] for x, y in sd[m]], p1 - p0)})")
                pool = [_mean([sd[m][i][1][c] - sd[m][i][0][c] for m in sw]) for i in range(a.n_boot)]
                row.append(cell(pool, _mean(pts)))
                L.append(" | ".join(row) + " |")
            L.append("")
    out = Path(a.out)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="Qwen3-1.7B,gemma-2-2b-it,Llama-3.2-3B-Instruct")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--mh-root", help="fine-tuned outputs root (default data/poc/mh; replicates: data/poc/seeds/s2028)")
    ap.add_argument("--out", default="reports/mech_cuedrop.md")
    ap.add_argument("--config")
    a = ap.parse_args()
    run(load_config(a.config), a)


if __name__ == "__main__":
    main()
