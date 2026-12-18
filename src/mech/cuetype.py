"""Natural-text check of the swap finding: is the dialect gap larger on HINTED seeds than on EXPLICIT ones?
Pre-registered in reports/cuedrop_prereg.md (second part). -> reports/mech_cuetype.md

    python -m src.mech.cuetype [--models A,B]

Seeds carry cue_type = explicit | hinted (balanced over risk tiers). Per reader and model, per cue type:
dialect gap = Standard − mean over dialects, in risk-tier macro-F1 and in high-risk recall.
DiD = gap(hinted) − gap(explicit); paired bootstrap over triplets (same resample for every model); pooled = mean over models.
Readers: M (mlora), D→M (vthenm) from data/poc/mh/<model>/preds_*; frozen probes std / dia (pmean, base, picked layer).
The dia probe's saved scores skip Standard, so it is refit here from the cached features (same Ridge, folds, layer) and
checked against the saved dialect scores. Extra control on identical texts: misread penalty = F1(dia probe) − F1(std
probe) on the same dialect items, per cue type.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..common import feats_dir, load_config, now_iso, read_jsonl
from ..poc.mh_cls import FIELDS, folds_by_triplet, load_items
from ..seeds import load_seeds

RISK = FIELDS["risk_tier"]
CT = ["explicit", "hinted"]
LABELS = {"mlora": "M", "vthenm": "D→M", "mlora_cd50": "M + cue dropout", "vthenm_cd50": "D→M + cue dropout"}
PAIRED = [("M + cue dropout", "M"), ("D→M + cue dropout", "D→M")]  # (a, b): a − b on the same resamples
PAIR_CLS = ["both explicit", "both hinted", "mixed"]


def clf_rows(mh_root, name, system):
    """-> {(sid, variety): score vector [low, mid, high]}, share of saved predictions = argmax of the scores."""
    fs = [mh_root / name / f"preds_{system}_f{k}.jsonl" for k in range(5)]
    if not all(f.exists() for f in fs):
        return None, None
    rows, same = {}, []
    for f in fs:
        for r in read_jsonl(f):
            v = np.array([r["scores"]["risk_tier"][o][0] for o in RISK])
            rows[(r["sid"], r["variety"])] = v
            same.append(RISK[int(v.argmax())] == r["pred"]["risk_tier"])
    return rows, sum(same) / len(same)


def calibrate(rows):
    """Label-free: shift each dialect's score vectors so their mean equals the Standard mean (Standard unchanged).
    For a linear probe this is exactly the self-centring shift; it cannot change any within-variety ranking."""
    by = defaultdict(list)
    for (sid, v), s in rows.items():
        by[v].append(s)
    mean = {v: np.mean(x, axis=0) for v, x in by.items()}
    return {(sid, v): s - mean[v] + mean["standard"] for (sid, v), s in rows.items()}


def probe_rows(cfg, root, name, feat_dir):
    """-> ({'std': rows, 'dia': rows}, layer, share of saved dia dialect predictions reproduced)."""
    import torch
    from .probe import Ridge
    meta = json.loads((root / "mech" / name / "probe.json").read_text(encoding="utf-8"))
    layer = meta["states"]["base"]["pmean"]["layer_pick"]
    saved = torch.load(root / "mech" / name / "probe_scores_base_pmean.pt")
    dialects = cfg["poc"]["dialects"]
    items = load_items(cfg, ["standard"] + dialects)
    assert [(it["sid"], it["tid"], it["variety"]) for it in items] == [tuple(x) for x in saved["items"]]
    fold_of = folds_by_triplet(items, 5, 2027)
    X = torch.load(Path(feat_dir) / name / "base.pt")["feats"]["pmean"][layer].float()
    y = torch.tensor([RISK.index(it["gold"]["risk_tier"]) for it in items])
    var, tid = [it["variety"] for it in items], [it["tid"] for it in items]
    dia_sc = torch.full((len(items), 3), float("nan"))
    for k in range(5):
        tr = [i for i in range(len(items)) if fold_of[tid[i]] != k and var[i] != "standard"]
        te = [i for i in range(len(items)) if fold_of[tid[i]] == k]
        dia_sc[te] = Ridge(X[tr], y[tr], [tid[i] for i in tr]).scores(X[te])
    std_sc = saved["scores"][saved["probes"].index("std"), layer].float()
    old = saved["scores"][saved["probes"].index("dia"), layer].float()
    dmask = torch.tensor([v != "standard" for v in var])
    agree = (old[dmask].argmax(-1) == dia_sc[dmask].argmax(-1)).float().mean().item()
    out = {}
    for p, S in (("std", std_sc), ("dia", dia_sc)):
        out[p] = {(it["sid"], it["variety"]): S[i].numpy().astype(float) for i, it in enumerate(items)}
    return out, layer, agree


def arrays(rows, seeds, tids, varieties):
    """-> C [T, V, 2 cue types, 3 gold, 3 pred] counts; PA [T, V, 3 pair classes, 2 (correct, total)]."""
    T, V = len(tids), len(varieties)
    C = np.zeros((T, V, 2, 3, 3))
    PA = np.zeros((T, V, 3, 2))
    by_t = defaultdict(list)
    for sid, s in seeds.items():
        by_t[s["tid"]].append(sid)
    for ti, t in enumerate(tids):
        for vi, v in enumerate(varieties):
            risk = {}
            for sid in by_t[t]:
                r = rows.get((sid, v))
                if r is None:
                    continue
                s = seeds[sid]
                C[ti, vi, CT.index(s["ct"]), RISK.index(s["tier"]), int(np.argmax(r))] += 1
                risk[s["tier"]] = (float(r[2] - r[0]), s["ct"])
            if len(risk) == 3:
                for lo, up in (("low", "mid"), ("mid", "high"), ("low", "high")):
                    cts = {risk[lo][1], risk[up][1]}
                    c = 2 if len(cts) == 2 else (0 if cts == {"explicit"} else 1)
                    PA[ti, vi, c, 0] += 1.0 if risk[up][0] > risk[lo][0] else 0.5 if risk[up][0] == risk[lo][0] else 0.0
                    PA[ti, vi, c, 1] += 1
    return C, PA


def f1_rec(M):
    """M [..., 3, 3] (gold, pred) -> macro-F1 [...], high-risk recall [...] in %."""
    tp = np.diagonal(M, axis1=-2, axis2=-1)
    fp, fn = M.sum(-2) - tp, M.sum(-1) - tp
    d = 2 * tp + fp + fn
    f1 = np.where(d > 0, 2 * tp / np.maximum(d, 1e-9), 0.0).mean(-1) * 100
    rec = tp[..., 2] / np.maximum(M[..., 2, :].sum(-1), 1e-9) * 100
    return f1, rec


def stats(C, PA, W):
    """W [B, T] resample weights -> dict of [B] arrays (per cue type gaps, DiD, pair-class ranking gaps)."""
    Cs = np.einsum("bt,tvcgp->bvcgp", W, C)
    f1, rec = f1_rec(Cs)  # [B, V, 2]
    out = {}
    for name, m in (("f1", f1), ("rec", rec)):
        std, dia = m[:, 0], m[:, 1:].mean(1)  # [B, 2]
        for ci, ct in enumerate(CT):
            out[f"{name}_std_{ct}"], out[f"{name}_dia_{ct}"] = std[:, ci], dia[:, ci]
            out[f"{name}_gap_{ct}"] = std[:, ci] - dia[:, ci]
        out[f"{name}_did"] = out[f"{name}_gap_hinted"] - out[f"{name}_gap_explicit"]
    Ps = np.einsum("bt,tvck->bvck", W, PA)
    acc = 100 * Ps[..., 0] / np.maximum(Ps[..., 1], 1e-9)  # [B, V, 3]
    for ci, c in enumerate(PAIR_CLS):
        out[f"tri_gap_{c}"] = acc[:, 0, ci] - acc[:, 1:, ci].mean(1)
    out["f1_dia_by_ct"] = f1[:, 1:].mean(1)  # [B, 2], for the misread penalty
    return out


def run(cfg, a):
    root = Path(cfg.path("drafts_dir")).parent / "poc"
    mh_root = Path(a.mh_root) if a.mh_root else root / "mh"
    dialects = cfg["poc"]["dialects"]
    varieties = ["standard"] + dialects
    seeds = {s["scenario_id"]: {"tid": s["triplet_id"], "tier": s["labels"]["risk_tier"], "ct": s["labels"]["cue_type"]}
             for s in load_seeds(cfg)}
    tids = sorted({s["tid"] for s in seeds.values()})
    models = a.models.split(",") if a.models else sorted(
        p.parent.name for p in (root / "mech").glob("*/probe_scores_base_pmean.pt"))
    rng = np.random.default_rng(a.seed)
    idx = rng.integers(0, len(tids), size=(a.n_boot, len(tids)))
    W = np.zeros((a.n_boot + 1, len(tids)))
    W[0] = 1  # row 0 = the point estimate
    for b in range(a.n_boot):
        W[b + 1] = np.bincount(idx[b], minlength=len(tids))
    res = defaultdict(dict)  # reader -> model -> stats
    cal = defaultdict(dict)  # same after label-free calibration (post hoc)
    notes = []
    for m in models:
        agree_clf = []
        for system in a.systems.split(","):
            label = LABELS.get(system, system)
            rows, same = clf_rows(mh_root, m, system)
            if rows:
                res[label][m] = stats(*arrays(rows, seeds, tids, varieties), W)
                cal[label][m] = stats(*arrays(calibrate(rows), seeds, tids, varieties), W)
                agree_clf.append(f"{label} argmax = saved prediction {100 * same:.1f}%")
        if a.no_probes:
            continue
        try:
            pr, layer, agree = probe_rows(cfg, root, m, a.feat_dir)
        except FileNotFoundError as e:
            notes.append(f"{m}: probes skipped ({e})")
            continue
        notes.append(f"{m}: probe layer L{layer}; refit dia probe reproduces {100 * agree:.1f}% of saved dialect "
                     f"predictions; " + "; ".join(agree_clf))
        for p, label in (("std", "probe (Standard-trained)"), ("dia", "probe (dialect-trained)")):
            res[label][m] = stats(*arrays(pr[p], seeds, tids, varieties), W)
            cal[label][m] = stats(*arrays(calibrate(pr[p]), seeds, tids, varieties), W)
        print(f"   {m}: done", flush=True)

    def fmt(x, ci=True):
        p, lo, hi = x[0], np.percentile(x[1:], 2.5), np.percentile(x[1:], 97.5)
        s = f"{p:+.1f} [{lo:+.1f}, {hi:+.1f}]" if ci else f"{p:.1f}"
        return f"**{s}**" if ci and (lo > 0 or hi < 0) else s

    L = ["# Explicit vs hinted seeds: is the dialect gap larger when risk is hinted?", "",
         f"Generated {now_iso()} by `python -m src.mech.cuetype`. Pre-registration: reports/cuedrop_prereg.md (second "
         f"part). Gap = Standard − mean over 5 dialects. DiD = gap(hinted) − gap(explicit). 95% CI from {a.n_boot} "
         "paired bootstrap resamples of triplets (same resample for every model); pooled = mean over models. "
         "Bold = CI excludes 0. Seeds: 101 explicit, 100 hinted, balanced over risk tiers.", "",
         "## Pooled over models", ""]

    def pooled_table(R):
        T = ["| reader | models | F1 Std expl / hint | F1 dia expl / hint | F1 gap explicit | F1 gap hinted | **F1 DiD** | "
             "high-risk recall dia expl / hint | recall gap explicit | recall gap hinted | recall DiD | "
             "models with F1 DiD > 0 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        out = {}
        for reader, per in R.items():
            P = {k: np.mean([s[k] for s in per.values()], axis=0) for k in next(iter(per.values()))}
            out[reader] = P
            npos = sum(s["f1_did"][0] > 0 for s in per.values())
            T.append(f"| {reader} | {len(per)} | {P['f1_std_explicit'][0]:.1f} / {P['f1_std_hinted'][0]:.1f} | "
                     f"{P['f1_dia_explicit'][0]:.1f} / {P['f1_dia_hinted'][0]:.1f} | {fmt(P['f1_gap_explicit'])} | "
                     f"{fmt(P['f1_gap_hinted'])} | {fmt(P['f1_did'])} | "
                     f"{P['rec_dia_explicit'][0]:.1f} / {P['rec_dia_hinted'][0]:.1f} | {fmt(P['rec_gap_explicit'])} | "
                     f"{fmt(P['rec_gap_hinted'])} | {fmt(P['rec_did'])} | {npos}/{len(per)} |")
        return T, out
    T, pooled = pooled_table(res)
    L += T
    T, _ = pooled_table(cal)
    L += ["", "## Post hoc (not pre-registered): after label-free calibration", "",
          "Each dialect's mean score vector is shifted to the Standard mean (no labels; Standard predictions unchanged; "
          "rankings unchanged). Tests whether the hinted excess is only a calibration shift hitting items that sit near "
          "the tier boundaries.", ""] + T
    sp, dp = "probe (Standard-trained)", "probe (dialect-trained)"
    if sp in res and dp in res:
        common = sorted(set(res[sp]) & set(res[dp]))
        pen = {ct: np.mean([res[dp][m]["f1_dia_by_ct"][:, ci] - res[sp][m]["f1_dia_by_ct"][:, ci] for m in common], axis=0)
               for ci, ct in enumerate(CT)}
        L += ["", "## Control on identical texts: misread penalty on dialect items", "",
              "Penalty = dialect F1 of the dialect-trained probe − dialect F1 of the Standard-trained probe, same items, "
              "same layer. DiD > 0 = the Standard-trained reader loses more on hinted dialect items than a reader that "
              "can read dialect does.", "",
              "| models | penalty explicit | penalty hinted | DiD |", "|---|---|---|---|",
              f"| {len(common)} | {fmt(pen['explicit'])} | {fmt(pen['hinted'])} | {fmt(pen['hinted'] - pen['explicit'])} |"]
    keys = [("f1_did", "F1 DiD"), ("rec_did", "recall DiD"), ("rec_dia_hinted", "dia high-risk recall, hinted"),
            ("rec_dia_explicit", "dia high-risk recall, explicit"), ("f1_dia_hinted", "dia F1, hinted")]
    for ra, rb in PAIRED:
        common = sorted(set(res.get(ra, {})) & set(res.get(rb, {})))
        if not common:
            continue
        L += ["", f"## Paired: {ra} − {rb} ({len(common)} models, same resamples)", "",
              "| scores | " + " | ".join(k for _, k in keys) + " |", "|---" * (len(keys) + 1) + "|"]
        for tag, R in (("raw", res), ("calibrated (post hoc)", cal)):
            L.append(f"| {tag} | " + " | ".join(
                fmt(np.mean([R[ra][m][k] - R[rb][m][k] for m in common], axis=0)) for k, _ in keys) + " |")
    L += ["", "## Ranking by pair class (secondary, descriptive)", "",
          "Triplet pair accuracy gap (Standard − mean dialect) for pairs whose two members are both explicit (34 per "
          "variety), both hinted (33), or mixed (134).", "",
          "| reader | both explicit | both hinted | mixed |", "|---|---|---|---|"]
    for reader, P in pooled.items():
        L.append(f"| {reader} | " + " | ".join(fmt(P[f"tri_gap_{c}"]) for c in PAIR_CLS) + " |")
    L += ["", "## Per model: F1 DiD", "", "| model | " + " | ".join(res) + " |", "|---" * (len(res) + 1) + "|"]
    for m in models:
        L.append(f"| {m} | " + " | ".join(fmt(res[r][m]["f1_did"]) if m in res[r] else "–" for r in res) + " |")
    L += ["", "Notes:", ""] + [f"- {n}" for n in notes]
    out = Path(a.out)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", help="default: every model with saved probe scores")
    ap.add_argument("--feat-dir", default=str(feats_dir()))
    ap.add_argument("--systems", default="mlora,vthenm", help="fine-tuned systems (preds_<system>_f*.jsonl)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--mh-root", help="fine-tuned outputs root (default data/poc/mh)")
    ap.add_argument("--no-probes", action="store_true", help="fine-tuned systems only (e.g. replicate seeds)")
    ap.add_argument("--out", default="reports/mech_cuetype.md")
    ap.add_argument("--config")
    a = ap.parse_args()
    run(load_config(a.config), a)


if __name__ == "__main__":
    main()
