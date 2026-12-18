"""Gold check (pre-registered in reports/gold_prereg.md): the same readers on Standard, silver draft and native-corrected
(gold) text of the same scenarios -> reports/gold_eval.md

    python -m src.mech.gold_eval [--models A,B] [--readers mlora,vthenm,...]

Inputs: data/gold/items.jsonl scored by every reader as an extra set:
  fine-tuned  data/poc/mh/<model>/extra/gold_<system>_f*.jsonl   (mh_cls --extra data/gold/items.jsonl)
  probes      data/poc/mech/<model>/gold_probe_pmean.jsonl       (swap probe --items data/gold/items.jsonl)
A unit = one gold version (scenario, dialect, corrector) with its Standard seed and silver draft.
Accuracy = risk-tier accuracy. Ranking = across-item pair accuracy inside each (dialect, corrector) group: share of
item pairs with different gold tiers where riskiness (score high − score low) is ordered correctly (chance 50;
calibration-free). Bootstrap over scenarios (same resample for every model and reader); pooled = mean over models.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..common import load_config, now_iso, read_jsonl
from .swap import reader_rows

TIER = {"low": 0, "mid": 1, "high": 2}
LABEL = {"mlora": "M", "vthenm": "D→M", "cthenm": "control→M", "dlora": "M-dia", "mix": "M-both",
         "mlora_cd50": "M + cue dropout", "vthenm_cd50": "D→M + cue dropout",
         "probe_std": "probe (Standard-trained)", "probe_dia": "probe (silver-dialect-trained)"}
VERS = ["std", "silver", "gold"]


def table(rows):
    """-> {(sid, variety): (correct, riskiness)}"""
    out = {}
    for r in rows:
        sc = r["scores"]["risk_tier"]
        out[(r["sid"], r["variety"])] = (r["pred"]["risk_tier"] == r["gold"]["risk_tier"], sc["high"][0] - sc["low"][0])
    return out


def arrays(T, groups, sid_index):
    """groups: {(dialect, corrector): [(sid, tier, cue_type)]} -> per group: correct [3, n], risk [3, n], tier [n],
    is_high [n], sid indices [n], hinted [n]. Missing rows make the group unusable (None)."""
    out = {}
    for (d, k), units in groups.items():
        corr, risk = np.zeros((3, len(units))), np.zeros((3, len(units)))
        for j, (sid, tier, ct) in enumerate(units):
            for vi, v in enumerate(("standard", d, f"{d}@{k}")):
                x = T.get((sid, v))
                if x is None:
                    return None
                corr[vi, j], risk[vi, j] = x
        tiers = np.array([TIER[t] for _, t, _ in units])
        out[(d, k)] = {"corr": corr, "risk": risk, "tier": tiers, "high": tiers == 2,
                       "sid": np.array([sid_index[s] for s, _, _ in units]), "hinted": np.array([c == "hinted" for _, _, c in units])}
    return out


def stats(A, W, mask_fn=None):
    """W [B, n_scenarios] resample counts -> dict of [B, 3] (Standard, silver, gold): accuracy, high recall, ranking;
    plus per-dialect accuracy."""
    B = W.shape[0]
    acc_n, acc_d = np.zeros((B, 3)), np.zeros((B, 1))
    rec_n, rec_d = np.zeros((B, 3)), np.zeros((B, 1))
    rk_n, rk_d = np.zeros((B, 3)), np.zeros((B, 1))
    per_d = defaultdict(lambda: [np.zeros((B, 3)), np.zeros((B, 1))])
    for (d, k), g in A.items():
        m = np.ones(len(g["tier"]), bool) if mask_fn is None else mask_fn(g)
        if not m.any():
            continue
        w = W[:, g["sid"][m]]  # [B, n]
        c = g["corr"][:, m]
        acc_n += w @ c.T
        acc_d += w.sum(1, keepdims=True)
        per_d[d][0] += w @ c.T
        per_d[d][1] += w.sum(1, keepdims=True)
        h = g["high"][m]
        rec_n += w[:, h] @ c[:, h].T
        rec_d += w[:, h].sum(1, keepdims=True)
        t = g["tier"][m]
        valid = (t[:, None] != t[None, :]).astype(float)  # pairs with different tiers
        for vi in range(3):
            r = g["risk"][vi, m]
            up = t[:, None] > t[None, :]
            ok = np.where(up, (r[:, None] > r[None, :]) + 0.5 * (r[:, None] == r[None, :]), 0.0)
            rk_n[:, vi] += np.einsum("bi,ij,bj->b", w, ok, w)
        rk_d += np.einsum("bi,ij,bj->b", w, valid, w)[:, None] / 2
    out = {"acc": 100 * acc_n / np.maximum(acc_d, 1e-9), "rec": 100 * rec_n / np.maximum(rec_d, 1e-9),
           "rank": 100 * rk_n / np.maximum(rk_d, 1e-9)}
    for d, (n_, d_) in per_d.items():
        out[f"acc_{d}"] = 100 * n_ / np.maximum(d_, 1e-9)
    return out


def fmt_ci(x):
    p, lo, hi = x[0], np.percentile(x[1:], 2.5), np.percentile(x[1:], 97.5)
    s = f"{p:+.1f} [{lo:+.1f}, {hi:+.1f}]"
    return f"**{s}**" if lo > 0 or hi < 0 else s


def run(cfg, a):
    root = Path(cfg.path("drafts_dir")).parent / "poc"
    items = read_jsonl(cfg.root / "data" / "gold" / "items.jsonl")
    if not items:
        raise SystemExit("no data/gold/items.jsonl: run python -m src.curation.import_gold first")
    from ..seeds import load_seeds
    ct = {s["scenario_id"]: s["labels"]["cue_type"] for s in load_seeds(cfg)}
    groups = defaultdict(list)
    for it in items:
        if "@" in it["variety"]:
            d, k = it["variety"].split("@")
            groups[(d, k)].append((it["sid"], it["gold"]["risk_tier"], ct[it["sid"]]))
    sids = sorted({s for g in groups.values() for s, _, _ in g})
    sid_index = {s: i for i, s in enumerate(sids)}
    rng = np.random.default_rng(a.seed)
    W = np.ones((a.n_boot + 1, len(sids)))
    for b in range(a.n_boot):
        W[b + 1] = np.bincount(rng.integers(0, len(sids), len(sids)), minlength=len(sids))
    models = a.models.split(",") if a.models else sorted(p.name for p in (root / "mh").iterdir() if p.is_dir()
                                                          and not p.name.startswith("_"))
    readers = a.readers.split(",")
    masks = {"all": None, "explicit": lambda g: ~g["hinted"], "hinted": lambda g: g["hinted"]}
    res = defaultdict(dict)  # (reader, mask) -> model -> stats
    for m in models:
        for r in readers:
            rows = reader_rows(cfg, m, r, "pmean", tag="gold", mh_root=a.mh_root)
            if not rows:
                continue
            A = arrays(table(rows), groups, sid_index)
            if A is None:
                continue
            for mk, fn in masks.items():
                res[(r, mk)][m] = stats(A, W, fn)
    n_units = sum(len(g) for g in groups.values())
    L = ["# Gold check: Standard vs silver draft vs native-corrected text, same scenarios", "",
         f"Generated {now_iso()} by `python -m src.mech.gold_eval`. Pre-registration: reports/gold_prereg.md. "
         f"{n_units} gold versions ({len(groups)} dialect × corrector groups, {len(sids)} scenarios). Pooled = mean over "
         f"models; 95% CI from {a.n_boot} bootstrap resamples of scenarios. Bold = CI excludes 0. Ranking = across-item "
         "pair accuracy (chance 50).", "",
         "| group | gold versions |", "|---|---|"] + [f"| {d} / {k} | {len(v)} |" for (d, k), v in sorted(groups.items())]
    L += ["", "## Primary: risk-tier accuracy, gold − silver (pooled over models)", "",
          "| reader | models | accuracy Std / silver / gold | **gold − silver** | gap Std − silver | gap Std − gold | "
          "ranking Std / silver / gold | ranking gold − silver | high-risk recall Std / silver / gold | recall gold − silver |",
          "|---|---|---|---|---|---|---|---|---|---|"]

    def pooled(per, key):
        return np.mean([s[key] for s in per.values()], axis=0)  # [B+1, 3]
    for r in readers:
        per = res.get((r, "all"))
        if not per:
            L.append(f"| {LABEL.get(r, r)} | 0 | not run | | | | | | | |")
            continue
        acc, rk, rec = pooled(per, "acc"), pooled(per, "rank"), pooled(per, "rec")
        L.append(f"| {LABEL.get(r, r)} | {len(per)} | " + " / ".join(f"{acc[0, i]:.1f}" for i in range(3)) + " | "
                 f"{fmt_ci(acc[:, 2] - acc[:, 1])} | {fmt_ci(acc[:, 0] - acc[:, 1])} | {fmt_ci(acc[:, 0] - acc[:, 2])} | "
                 + " / ".join(f"{rk[0, i]:.1f}" for i in range(3)) + f" | {fmt_ci(rk[:, 2] - rk[:, 1])} | "
                 + " / ".join(f"{rec[0, i]:.1f}" for i in range(3)) + f" | {fmt_ci(rec[:, 2] - rec[:, 1])} |")
    dias = sorted({d for d, _ in groups})
    L += ["", "## Per dialect: accuracy gold − silver (pooled over models; descriptive)", "",
          "| reader | " + " | ".join(dias) + " |", "|---" * (len(dias) + 1) + "|"]
    for r in readers:
        per = res.get((r, "all"))
        if per:
            cells = []
            for d in dias:
                x = np.mean([s[f"acc_{d}"] for s in per.values() if f"acc_{d}" in s], axis=0)
                cells.append(f"{x[0, 1]:.1f} → {x[0, 2]:.1f} ({fmt_ci(x[:, 2] - x[:, 1])})")
            L.append(f"| {LABEL.get(r, r)} | " + " | ".join(cells) + " |")
    L += ["", "## By cue type: accuracy gold − silver (descriptive)", "",
          "| reader | explicit | hinted |", "|---|---|---|"]
    for r in readers:
        if res.get((r, "explicit")) and res.get((r, "hinted")):
            cells = []
            for mk in ("explicit", "hinted"):
                x = pooled(res[(r, mk)], "acc")
                cells.append(f"{x[0, 1]:.1f} → {x[0, 2]:.1f} ({fmt_ci(x[:, 2] - x[:, 1])})")
            L.append(f"| {LABEL.get(r, r)} | " + " | ".join(cells) + " |")
    L += ["", "## Per model: M accuracy silver → gold", "", "| model | Std | silver | gold | gold − silver |",
          "|---|---|---|---|---|"]
    for m, s in sorted(res.get(("mlora", "all"), {}).items()):
        L.append(f"| {m} | {s['acc'][0, 0]:.1f} | {s['acc'][0, 1]:.1f} | {s['acc'][0, 2]:.1f} | "
                 f"{fmt_ci(s['acc'][:, 2] - s['acc'][:, 1])} |")
    out = Path(a.out)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", help="default: every model folder in data/poc/mh")
    ap.add_argument("--readers", default="mlora,vthenm,cthenm,dlora,mix,mlora_cd50,vthenm_cd50,probe_std,probe_dia")
    ap.add_argument("--mh-root", help="fine-tuned outputs root (default data/poc/mh)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", default="reports/gold_eval.md")
    ap.add_argument("--config")
    a = ap.parse_args()
    run(load_config(a.config), a)


if __name__ == "__main__":
    main()
