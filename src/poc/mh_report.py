"""Report for the M proof of concept: Standard vs dialect, zero-shot vs M-LoRA, every model.

    python -m src.poc.mh_report            # -> reports/poc_mh.md
    python -m src.poc.mh_report --include-test

Main number: risk-tier macro-F1 (3 balanced classes, chance = 33.3) and high-risk recall.
Dialect gap = Standard − mean over dialects, paired bootstrap over scenarios (95% CI).
Kept = share of the above-chance skill that survives in dialect: (dialect F1 − 33.3) ÷ (Standard F1 − 33.3)
(1.0 = nothing lost in dialect). Zero-shot scores are near chance with degenerate label preferences, so a
ratio of gains over zero-shot would be unstable; chance (33.3) is the fixed reference instead.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from ..common import load_config, now_iso, read_jsonl
from .mh_cls import FIELDS


def load(model_dir):
    rows = defaultdict(list)  # system -> rows
    for f in sorted(model_dir.glob("preds_*.jsonl")):
        for r in read_jsonl(f):
            rows[r["system"]].append(r)
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8")) if (model_dir / "meta.json").exists() else {}
    return rows, meta


SYSTEMS = {"zeroshot": "zero-shot", "mlora": "M (mental health, Standard)",
           "dlora": "M-dia (mental health, dialect text)", "mix": "M-both (mental health, Standard + dialect)",
           "vlora": "D (Vashantor only, no mental health)", "vthenm": "D→M (Vashantor, then mental health on Standard)",
           "cthenm": "control→M (Vashantor Standard→Standard copy, then mental health)",
           "mrerun": "M re-run, raw dialect (pair for D translates → M)",
           "mtrans": "D translates → M answers"}


def complete(rs):
    """All 5 folds present (a model still running shows partial folds)."""
    return bool(rs) and {r["fold"] for r in rs} == set(range(5))


def std_dia(rs, dialects):
    bv = by_variety(rs)
    return (tier_f1(bv["standard"]), sum(tier_f1(bv[d]) for d in dialects) / len(dialects),
            high_recall(bv["standard"]), sum(high_recall(bv[d]) for d in dialects) / len(dialects))


def cross_test(models, dialects):
    """The supervisor's design: D (dialect only) and M (mental health only), each asked the other's questions."""
    have = [(n, rows, meta) for n, rows, meta in models if rows.get("vlora") and complete(rows.get("mlora"))]
    if not have:
        return []
    L = ["## Cross test: D (dialect only) vs M (mental health only)", "",
         "* **D**: LoRA trained on Vashantor only (dialect → Standard translation of the train split, 5 dialects, "
         "no mental-health data), then asked the mental-health questions with the label definitions (like zero-shot).",
         "* **M**: LoRA trained on the Standard mental-health scenarios only (5 folds by triplet).",
         "* **D→M**: D's adapter merged into the model, then M's training on top (same folds).",
         "* Vashantor loss: per-token loss translating unseen Vashantor test sentences into Standard "
         "(lower = understands the dialect better), before and after D's training.", "",
         "| model | Vashantor loss before → after D | zero-shot Std / dia | M Std / **dia** | D **Std** / dia | "
         "D→M Std / dia | D − zero-shot on dia | D→M − M on dia |", "|---|---|---|---|---|---|---|---|"]
    rec = ["", "High-risk recall, Standard / dialects:", "", "| model | zero-shot | M | D | D→M |", "|---|---|---|---|---|"]
    m_dia, d_std, d_wins, dz_all, dm_all, dm_sig = [], [], 0, [], [], 0
    for name, rows, meta in have:
        z, m, d = (std_dia(rows[k], dialects) for k in ("zeroshot", "mlora", "vlora"))
        vm = std_dia(rows["vthenm"], dialects) if complete(rows.get("vthenm")) else None
        v = meta.get("runs", {}).get("vlora", {})
        dz = system_diff(rows["vlora"], rows["zeroshot"], dialects, tier_f1)
        dz_all.append(dz[0])
        m_dia.append(m[1])
        d_std.append(d[0])
        d_wins += d[0] > m[1]
        cell_vm, cell_dm = "–", "–"
        if vm:
            dm = system_diff(rows["vthenm"], rows["mlora"], dialects, tier_f1)
            dm_all.append(dm[0])
            dm_sig += dm[1] > 0
            cell_vm, cell_dm = f"{vm[0]:.1f} / {vm[1]:.1f}", f"{dm[0]:+.1f} [{dm[1]:+.1f}, {dm[2]:+.1f}]"
        L.append(f"| {name} | {v.get('vashantor_test_nll_before', '–')} → {v.get('vashantor_test_nll_after', '–')} | "
                 f"{z[0]:.1f} / {z[1]:.1f} | {m[0]:.1f} / **{m[1]:.1f}** | **{d[0]:.1f}** / {d[1]:.1f} | {cell_vm} | "
                 f"{dz[0]:+.1f} [{dz[1]:+.1f}, {dz[2]:+.1f}] | {cell_dm} |")
        rec.append(f"| {name} | {z[2]:.0f} / {z[3]:.0f} | {m[2]:.0f} / {m[3]:.0f} | {d[2]:.0f} / {d[3]:.0f} | "
                   + (f"{vm[2]:.0f} / {vm[3]:.0f}" if vm else "–") + " |")
    n = len(have)
    L += ["", f"M asked dialect questions: mean {sum(m_dia) / n:.1f}. D asked Standard questions: mean {sum(d_std) / n:.1f} "
          f"(D higher in {d_wins} of {n} models). D − zero-shot on dialect: mean {sum(dz_all) / n:+.1f}."]
    if dm_all:
        L.append(f"D→M − M on dialect: mean {sum(dm_all) / len(dm_all):+.1f} over {len(dm_all)} models (95% CI above 0 in {dm_sig}).")
    return L + rec + [""]



def macro_f1(gold, pred, labels):
    """Same as sklearn f1_score(average='macro', zero_division=0), ~50x faster (bootstrap)."""
    tot = 0.0
    for lab in labels:
        tp = fp = fn = 0
        for g, p in zip(gold, pred):
            if p == lab:
                tp, fp = tp + (g == lab), fp + (g != lab)
            elif g == lab:
                fn += 1
        d = 2 * tp + fp + fn
        tot += 2 * tp / d if d else 0.0
    return 100 * tot / len(labels)


def tier_f1(rs):
    return macro_f1([r["gold"]["risk_tier"] for r in rs], [r["pred"]["risk_tier"] for r in rs], FIELDS["risk_tier"])


def high_recall(rs):
    h = [r for r in rs if r["gold"]["risk_tier"] == "high"]
    return 100 * sum(r["pred"]["risk_tier"] == "high" for r in h) / max(1, len(h))


def field_f1(rs, f):
    return macro_f1([r["gold"][f] for r in rs], [r["pred"][f] for r in rs], FIELDS[f])


def by_variety(rs):
    out = defaultdict(list)
    for r in rs:
        out[r["variety"]].append(r)
    return out


def dialect_gap(rs, metric, n_boot=1000, seed=2027):
    """Standard − mean(dialects) on the scenarios present in every variety; paired bootstrap over scenarios."""
    bv = by_variety(rs)
    dias = [v for v in bv if v != "standard"]
    if "standard" not in bv or not dias:
        return None
    sids = set(r["sid"] for r in bv["standard"])
    for d in dias:
        sids &= {r["sid"] for r in bv[d]}
    sids = sorted(sids)
    idx = {v: {r["sid"]: r for r in bv[v]} for v in bv}

    def gap(sample):
        std = metric([idx["standard"][s] for s in sample])
        return std - sum(metric([idx[d][s] for s in sample]) for d in dias) / len(dias)

    point = gap(sids)
    rng = random.Random(seed)
    boots = sorted(gap([rng.choice(sids) for _ in sids]) for _ in range(n_boot))
    return point, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1], len(sids)


def system_diff(ra, rb, varieties, metric, n_boot=1000, seed=2027):
    """metric(system a) − metric(system b), each = mean over `varieties` of the per-variety metric, on the same
    scenarios; paired bootstrap over scenarios. -> (point, lo, hi)."""
    ia = {(r["sid"], r["variety"]): r for r in ra}
    ib = {(r["sid"], r["variety"]): r for r in rb}
    sids = sorted({s for s, v in ia if v in varieties and all((s, w) in ia and (s, w) in ib for w in varieties)})

    def val(idx, sample):
        return sum(metric([idx[(s, v)] for s in sample]) for v in varieties) / len(varieties)

    def diff(sample):
        return val(ia, sample) - val(ib, sample)

    rng = random.Random(seed)
    boots = sorted(diff([rng.choice(sids) for _ in sids]) for _ in range(n_boot))
    return diff(sids), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def d_vs_m(models, dialects):
    """The cross test: M (trained on Standard) vs D (trained on dialects) vs M+D, on Standard and on dialects."""
    have = [(n, {s: (rs if complete(rs) else None) for s, rs in rows.items()}) for n, rows, _ in models
            if complete(rows.get("mlora")) and complete(rows.get("dlora"))]
    if not have:
        return []
    L = ["## Mental-health training in dialect text: M vs M-dia vs M-both", "",
         "Same held-out scenarios and folds, same number of training passes per scenario (M: 5 epochs of Standard; "
         "M-dia: 1 epoch of each of the 5 dialect versions; M-both: 1 epoch of Standard + 5 dialects = 6 passes). "
         "Only the language of the training text differs. Risk-tier macro-F1; dialects = mean of the 5.", "",
         "| model | M on Std | M on dia | M-dia on Std | M-dia on dia | M-both on Std | M-both on dia | M-dia − M on dialects | M-dia − M on Standard |",
         "|---|---|---|---|---|---|---|---|---|"]
    rec = ["", "High-risk recall (of 100 truly high-risk people, how many are flagged high), Standard / dialects:", "",
           "| model | M | M-dia | M-both |", "|---|---|---|---|"]
    wins, sig, diffs = 0, 0, []
    for name, rows in have:
        cells, rcells = [], []
        for system in ("mlora", "dlora", "mix"):
            rs = rows.get(system)
            if not rs:
                cells += ["–", "–"]
                rcells.append("–")
                continue
            bv = by_variety(rs)
            cells += [f"{tier_f1(bv['standard']):.1f}", f"{sum(tier_f1(bv[d]) for d in dialects) / len(dialects):.1f}"]
            rcells.append(f"{high_recall(bv['standard']):.0f} / {sum(high_recall(bv[d]) for d in dialects) / len(dialects):.0f}")
        dd = system_diff(rows["dlora"], rows["mlora"], dialects, tier_f1)
        ds = system_diff(rows["dlora"], rows["mlora"], ["standard"], tier_f1)
        wins += dd[0] > 0
        sig += dd[1] > 0
        diffs.append(dd[0])
        L.append(f"| {name} | " + " | ".join(cells) + f" | {dd[0]:+.1f} [{dd[1]:+.1f}, {dd[2]:+.1f}] | "
                 f"{ds[0]:+.1f} [{ds[1]:+.1f}, {ds[2]:+.1f}] |")
        rec.append(f"| {name} | " + " | ".join(rcells) + " |")
    L += ["", f"M-dia beats M on dialect input in {wins} of {len(have)} models (95% CI above 0 in {sig}); "
          f"mean M-dia − M on dialects {sum(diffs) / len(diffs):+.1f} F1."]
    return L + rec + [""]


def build(cfg, include_test=False):
    root = Path(cfg.path("drafts_dir")).parent / "poc" / "mh"
    dialects = cfg["poc"]["dialects"]
    names = {d: cfg["dialects"][d]["name"] for d in dialects}
    models = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if d.name.startswith("_") and not include_test:
            continue
        rows, meta = load(d)
        if rows:
            models.append((d.name, rows, meta))
    models.sort(key=lambda m: m[2].get("params", 0))

    L = ["# Proof of concept: does mental-health fine-tuning on Standard Bangla carry over to dialects?", "",
         f"Generated {now_iso()}. 201 seed scenarios; dialect versions are Gemini 3.1 Flash-Lite drafts "
         "(silver: no human correction). Labels are the seed file's draft labels (not yet clinician-approved).",
         "", "* **zero-shot**: base model + instruction with label definitions, no training.",
         "* **M-LoRA**: LoRA trained on the Standard text only (5 folds by triplet, ~160 training scenarios per fold); "
         "every prediction is on a scenario the adapter never saw, in any variety.",
         "* Labels are scored by constrained option log-probability, so output-format errors cannot occur.",
         "* Risk-tier macro-F1: 3 balanced classes, chance = 33.3. Gap = Standard − mean of the 5 dialects "
         "(paired bootstrap 95% CI). Kept = (dialect F1 − 33.3) ÷ (Standard F1 − 33.3): share of above-chance skill kept in dialect.",
         "* **M-dia** / **M-both**: same folds, trained on the dialect versions (all 5) / on Standard + all 5 dialects "
         "(mental-health data in dialect).",
         "* **D** / **D→M**: trained on Vashantor dialect sentences only (no mental health) / D then M. See the cross test.", ""]
    L += cross_test(models, dialects)
    L += d_vs_m(models, dialects)
    L += ["## Risk tier", "",
         "| model | params | system | Standard F1 | dialects F1 | gap (CI) | high-risk recall Std / dia | kept |",
         "|---|---|---|---|---|---|---|---|"]
    per_dialect = []
    for name, rows, meta in models:
        gains = {}
        for system in SYSTEMS:
            rs = rows.get(system)
            if not rs:
                continue
            bv = by_variety(rs)
            dias = [d for d in dialects if d in bv]
            std = tier_f1(bv["standard"]) if "standard" in bv else float("nan")
            dia = sum(tier_f1(bv[d]) for d in dias) / len(dias) if dias else float("nan")
            hr_s = high_recall(bv["standard"]) if "standard" in bv else float("nan")
            hr_d = sum(high_recall(bv[d]) for d in dias) / len(dias) if dias else float("nan")
            g = dialect_gap(rs, tier_f1)
            gap = f"{g[0]:+.1f} [{g[1]:+.1f}, {g[2]:+.1f}]" if g else "–"
            gains[system] = (std, dia)
            transfer = f"{(dia - 33.3) / (std - 33.3):.2f}" if std - 33.3 >= 10 else "– (near chance)"
            label = SYSTEMS[system]
            L.append(f"| {name} | {meta.get('params', 0) / 1e9:.2f}B | {label} | {std:.1f} | {dia:.1f} | {gap} | "
                     f"{hr_s:.0f} / {hr_d:.0f} | {transfer} |")
            per_dialect.append((name, label, [tier_f1(bv[d]) if d in bv else float("nan") for d in ["standard"] + dialects]))
    L += ["", "## Risk-tier macro-F1 per variety", "",
          "| model | system | Standard | " + " | ".join(names[d] for d in dialects) + " |",
          "|---|---|---|" + "---|" * len(dialects)]
    for name, label, vals in per_dialect:
        L.append(f"| {name} | {label} | " + " | ".join(f"{v:.1f}" for v in vals) + " |")
    L += ["", "## Condition and referral (macro-F1, Standard / dialect mean)", "",
          "| model | system | condition | referral |", "|---|---|---|---|"]
    for name, rows, meta in models:
        for system in SYSTEMS:
            rs = rows.get(system)
            if not rs:
                continue
            bv = by_variety(rs)
            dias = [d for d in dialects if d in bv]
            cells = []
            for f in ("condition", "referral"):
                s = field_f1(bv["standard"], f) if "standard" in bv else float("nan")
                dd = sum(field_f1(bv[d], f) for d in dias) / len(dias) if dias else float("nan")
                cells.append(f"{s:.1f} / {dd:.1f}")
            L.append(f"| {name} | {SYSTEMS[system]} | " + " | ".join(cells) + " |")
    L += across_models(cfg, root, models, dialects, names)
    out = cfg.path("reports_dir") / "poc_mh.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out, "\n".join(L)


def across_models(cfg, root, models, dialects, names):
    """What predicts the gap? Tokenizer dialect penalty (per model) and draft distance from Standard (per dialect)."""
    import sacrebleu
    from scipy.stats import spearmanr

    from ..seeds import load_seeds
    from ..mt.textnorm import normalize

    L = ["", "## Across models: what predicts the dialect gap?", ""]
    tokf = root.parent / "tokenizer_fertility.json"
    tok = json.loads(tokf.read_text(encoding="utf-8")) if tokf.exists() else {}
    rows = []
    for name, rs, meta in models:
        m = rs.get("mlora")
        if not m:
            continue
        bv = by_variety(m)
        dias = [d for d in dialects if d in bv]
        gap = tier_f1(bv["standard"]) - sum(tier_f1(bv[d]) for d in dias) / len(dias)
        hr = high_recall(bv["standard"]) - sum(high_recall(bv[d]) for d in dias) / len(dias)
        rows.append((name, meta.get("params", 0) / 1e9, tok.get(name, {}).get("ratio"), gap, hr))
    L += ["| model | params | tokenizer dialect/Std tokens | M-LoRA gap (F1) | high-risk recall drop |", "|---|---|---|---|---|"]
    for n, p, r, g, h in sorted(rows, key=lambda x: (x[2] or 0, x[3])):
        L.append(f"| {n} | {p:.2f}B | {r if r is not None else '–'} | {g:+.1f} | {h:+.1f} |")
    have = [(r, g, h, p) for _, p, r, g, h in rows if r is not None]
    if len(have) >= 5:
        rho_g, p_g = spearmanr([x[0] for x in have], [x[1] for x in have])
        rho_h, p_h = spearmanr([x[0] for x in have], [x[2] for x in have])
        rho_s, p_s = spearmanr([x[3] for x in have], [x[1] for x in have])
        L += ["", f"Spearman across {len(have)} models: tokenizer ratio vs gap ρ = {rho_g:.2f} (p = {p_g:.3f}); "
              f"vs high-risk recall drop ρ = {rho_h:.2f} (p = {p_h:.3f}); model size vs gap ρ = {rho_s:.2f} (p = {p_s:.3f})."]
    # per dialect: how far are the drafts from Standard, and how hard is each dialect across models?
    seeds = {s["scenario_id"]: s["text"] for s in load_seeds(cfg)}
    drafts = {}
    for r in read_jsonl(cfg.path("drafts_dir") / "poc" / "v1" / "drafts.jsonl"):
        drafts.setdefault(r["dialect"], []).append((normalize(r["text_bn_dialect"]), normalize(seeds[r["scenario_id"]])))
    L += ["", "| dialect | draft distance: chrF++ vs Standard seed (lower = farther) | mean M-LoRA F1 across models | "
          "models where it is the worst dialect |", "|---|---|---|---|"]
    dist, mean_f1, worst = {}, {}, {d: 0 for d in dialects}
    for d in dialects:
        pairs = drafts.get(d, [])
        dist[d] = sacrebleu.corpus_chrf([h for h, _ in pairs], [[s for _, s in pairs]], word_order=2).score
        f1s = []
        for _, rs, _ in models:
            m = rs.get("mlora")
            if m:
                f1s.append(tier_f1(by_variety(m)[d]))
        mean_f1[d] = sum(f1s) / len(f1s)
    for _, rs, _ in models:
        m = rs.get("mlora")
        if m:
            bv = by_variety(m)
            worst[min(dialects, key=lambda d: tier_f1(bv[d]))] += 1
    for d in sorted(dialects, key=lambda d: dist[d]):
        L.append(f"| {names[d]} | {dist[d]:.1f} | {mean_f1[d]:.1f} | {worst[d]} / {sum(worst.values())} |")
    rho, p = spearmanr([dist[d] for d in dialects], [mean_f1[d] for d in dialects])
    L += ["", f"Spearman across the 5 dialects: draft distance vs mean M-LoRA F1 ρ = {rho:.2f} (p = {p:.3f}; n = 5, indicative only)."]
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-test", action="store_true")
    ap.add_argument("--config")
    a = ap.parse_args()
    out, text = build(load_config(a.config), a.include_test)
    print(text + f"\n-> {out}")


if __name__ == "__main__":
    main()
