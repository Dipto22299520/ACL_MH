"""Cross-dialect summary on Vashantor: BanglaT5 base vs Gemini, with a copy-the-input floor.

    python -m src.mt.summary          # -> reports/vashantor_summary.md

Only the systems in --systems are compared (default: banglat5 and Gemini), so every row is
like-for-like across dialects. Metrics come from the saved predictions (same normaliser and
scoring as everywhere else). The floor is what you get by returning the source sentence unchanged.
"""
import argparse
import json

import sacrebleu

from ..common import load_config, now_iso, read_jsonl
from .data import load_split, sides
from .metrics import rouge
from .report import CANDRABINDU, paired_delta
from .textnorm import normalize

DEFAULT_SYSTEMS = ["banglat5", "gemini-3.1-flash-lite_k8"]


def metrics(hyps, refs):
    h, r = [normalize(x) for x in hyps], [normalize(x) for x in refs]
    return {"chrf++": sacrebleu.corpus_chrf(h, [r], word_order=2).score, "bleu": sacrebleu.corpus_bleu(h, [r]).score,
            "rougeL": rouge(h, r, n_boot=0)["rougeL"]}


def build(cfg, systems):
    pdir = cfg.path("drafts_dir").parent / "mt" / "preds"
    dialects = list(cfg["vashantor"]["regions"])
    L = ["# Vashantor: BanglaT5 base vs Gemini 3.1 Flash-Lite across dialects", "",
         f"Generated {now_iso()}. Test set per dialect: 375 pairs. chrF++ / BLEU / ROUGE-L (x100). "
         f"Floor = the source sentence returned unchanged; **bold** = chrF++ gain over that floor, which is the "
         "fair way to compare across dialects (they differ a lot in how close they are to Standard). "
         f"Gap = {systems[-1]} − {systems[0]} chrF++, paired bootstrap 95% CI.", ""]
    notes = []
    for direction in ("std2dia", "dia2std"):
        label = "Standard → dialect (drafting direction)" if direction == "std2dia" else "dialect → Standard"
        L += [f"## {label}", "", "| dialect | floor | " + " | ".join(systems) + " | gap (chrF++) |",
              "|---|---|" + "---|" * len(systems) + "---|"]
        for d in dialects:
            test = load_split(cfg, d, "test")
            src, tgt = sides(direction)
            refs = [r[tgt] for r in test]
            floor = metrics([r[src] for r in test], refs)
            cells, hyps = [], {}
            for s in systems:
                f = pdir / f"{s}_{d}_{direction}.jsonl"
                meta = pdir / f"{s}_{d}_{direction}.meta.json"
                if not meta.exists():
                    cells.append("–")
                    continue
                p = {r["idx"]: r["hyp"] for r in read_jsonl(f)}
                hyps[s] = [p.get(r["idx"], "") for r in test]
                m = metrics(hyps[s], refs)
                fails = sum(json.loads(meta.read_text(encoding="utf-8")).get("failures", {}).values())
                cells.append(f"{m['chrf++']:.1f} (**{m['chrf++'] - floor['chrf++']:+.1f}**) / {m['bleu']:.1f} / {m['rougeL']:.1f}"
                             + (f" ({fails} failed)" if fails else ""))
            gap = "–"
            if len(hyps) == 2:
                a, b = hyps[systems[-1]], hyps[systems[0]]  # last − first
                dlt, lo, hi, _ = paired_delta([normalize(x) for x in a], [normalize(x) for x in b],
                                              [normalize(x) for x in refs])
                gap = f"{dlt:+.1f} [{lo:+.1f}, {hi:+.1f}]"
            L.append(f"| {cfg['dialects'][d]['name']} | {floor['chrf++']:.1f} / {floor['bleu']:.1f} / {floor['rougeL']:.1f} | "
                     + " | ".join(cells) + f" | {gap} |")
        L.append("")
    # orthography check: does the train/test spelling mismatch seen in Chittagong recur?
    L += ["## Spelling check: candrabindu (ঁ) on the dialect side, % of sentences", "",
          "| dialect | train | validation | test |", "|---|---|---|---|"]
    for d in dialects:
        rates = [100 * sum(CANDRABINDU in r["dialect_text"] for r in load_split(cfg, d, s)) / max(1, len(load_split(cfg, d, s)))
                 for s in ("train", "val", "test")]
        L.append(f"| {cfg['dialects'][d]['name']} | " + " | ".join(f"{x:.1f}" for x in rates) + " |")
    L += ["", "## Split consistency: how close is each split's dialect side to Standard? (chrF++ vs its Standard side)", "",
          "If test is much closer to Standard than train, systems that learned the train-set dialect are penalised for "
          "being *more* dialectal than the references (and can score below the floor).", "",
          "| dialect | train | validation | test | test − train |", "|---|---|---|---|---|"]
    for d in dialects:
        dist = []
        for s in ("train", "val", "test"):
            rows = load_split(cfg, d, s)
            dist.append(sacrebleu.corpus_chrf([normalize(r["dialect_text"]) for r in rows],
                                              [[normalize(r["standard"]) for r in rows]], word_order=2).score)
        warn = " ⚠" if abs(dist[2] - dist[0]) >= 8 else ""
        L.append(f"| {cfg['dialects'][d]['name']} | " + " | ".join(f"{x:.1f}" for x in dist) + f" | {dist[2] - dist[0]:+.1f}{warn} |")
    L += ["", "## Notes", "",
          "* BanglaT5 base: full fine-tune per dialect and direction, same recipe everywhere (AdamW, batch 32, max 40 "
          "epochs, early stopping on validation chrF++, beam 5, seed 2027).",
          "* Gemini: 8 retrieved train examples per sentence, thinking `medium`, temperature 1.0, prompt mt_v1. "
          "Run for Standard → dialect only outside Chittagong (budget decision 2026-11-08).",
          "* Single reference per sentence and unstandardised dialect spelling: absolute scores understate quality; "
          "compare systems within a dialect and against the floor.", ""]
    out = cfg.path("reports_dir") / "vashantor_summary.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out, "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default=",".join(DEFAULT_SYSTEMS))
    ap.add_argument("--config")
    a = ap.parse_args()
    out, text = build(load_config(a.config), a.systems.split(","))
    print(text + f"\n-> {out}")


if __name__ == "__main__":
    main()
