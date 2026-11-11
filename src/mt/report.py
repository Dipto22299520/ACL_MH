"""Compare every system on the Vashantor test set for one dialect.

    python -m src.mt.report --dialect chittagong     # -> reports/vashantor_<dialect>.md
"""
import argparse
import json
import random
import re

import sacrebleu

from ..common import load_config, now_iso, read_jsonl
from .data import load_split, sides
from .metrics import rouge
from .textnorm import normalize

DIR_LABEL = {"std2dia": "Standard → {d} (drafting direction)", "dia2std": "{d} → Standard (Vashantor paper direction)"}
CANDRABINDU = "ঁ"


def relaxed(text):
    """Spelling-tolerant view: drop candrabindu, which the Vashantor CTG test split never uses."""
    return normalize(text).replace(CANDRABINDU, "")


# Rough person check for Standard -> Chittagonian (regex lexicons; a sanity check, not a metric).
_SECOND_STD = re.compile(r"(তুমি|তোমার|তোমাকে|তোমায়|আপনি|আপনার|আপনাকে|তুই|তোর|তোকে|তোমরা|তোমাদের)")
_FIRST_STD = re.compile(r"(আমি|আমার|আমাকে|আমায়|আমরা|আমাদের)")
_SECOND_CTG = re.compile(r"(তুই|তুঁই|তোয়ার|তোঁয়ার|তুয়ার|তোরে|তোয়ারে|তোঁয়ারে|অনে|অনর|অনেরে|তোরা|তোয়ারা|তুমি|তোমার|আপনি|আপনার|তোর)")
_FIRST_CTG = re.compile(r"(আই|আঁই|আর|আঁর|আরে|আঁরে|আরা|আঁরা|আরার|আঁরার|আমি|আমার)")


def _has(rx, s):
    return any(rx.fullmatch(w) for w in normalize(s).replace("?", " ").replace("।", " ").split())


def person_check(rows):
    """rows: dicts with src/hyp. -> (% 'you' kept, n flipped to I/my, n 'you' sources, % I/my invented, n no-pronoun)"""
    sec = [r for r in rows if _has(_SECOND_STD, r["src"]) and not _has(_FIRST_STD, r["src"])]
    none = [r for r in rows if not _has(_FIRST_STD, r["src"]) and not _has(_SECOND_STD, r["src"])]
    kept = sum(_has(_SECOND_CTG, r["hyp"]) for r in sec)
    flip = sum(_has(_FIRST_CTG, r["hyp"]) and not _has(_SECOND_CTG, r["hyp"]) for r in sec)
    inv = sum(_has(_FIRST_CTG, r["hyp"]) for r in none)
    return 100 * kept / max(1, len(sec)), flip, len(sec), 100 * inv / max(1, len(none)), len(none)


def candrabindu_rates(cfg, dialect):
    out = {}
    for split in ("train", "val", "test"):
        rows = load_split(cfg, dialect, split)
        out[split] = 100 * sum(CANDRABINDU in r["dialect_text"] for r in rows) / len(rows)
    return out


def load_systems(cfg, dialect):
    pdir = cfg.path("drafts_dir").parent / "mt" / "preds"
    out = []
    for mp in sorted(pdir.glob(f"*_{dialect}_*.meta.json")):
        meta = json.loads(mp.read_text(encoding="utf-8"))
        preds = {r["idx"]: r["hyp"] for r in read_jsonl(mp.with_name(mp.name.replace(".meta.json", ".jsonl")))}
        out.append((meta, preds))
    return out


def paired_delta(h_a, h_b, refs, n_boot=1000, seed=2027):
    """chrF++(a) - chrF++(b) with a paired bootstrap 95% CI and the share of resamples where a <= b."""
    rng = random.Random(seed)
    n, deltas = len(refs), []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        rr = [[refs[i] for i in idx]]
        deltas.append(sacrebleu.corpus_chrf([h_a[i] for i in idx], rr, word_order=2).score
                      - sacrebleu.corpus_chrf([h_b[i] for i in idx], rr, word_order=2).score)
    deltas.sort()
    full = (sacrebleu.corpus_chrf(h_a, [refs], word_order=2).score - sacrebleu.corpus_chrf(h_b, [refs], word_order=2).score)
    return full, deltas[int(0.025 * n_boot)], deltas[int(0.975 * n_boot) - 1], sum(d <= 0 for d in deltas) / n_boot


def build(cfg, dialect):
    systems = load_systems(cfg, dialect)
    test = load_split(cfg, dialect, "test")
    dname = cfg["dialects"][dialect]["name"]
    L = [f"# Vashantor {dname}: fine-tuned BanglaT5 vs Gemini 3.1 Flash-Lite", "",
         f"Generated {now_iso()}. Test set: {len(test)} sentence pairs (Vashantor test split, Mendeley v2). "
         "All outputs and references pass through the same normaliser before scoring. "
         "BLEU = SacreBLEU (13a), chrF++ = chrF with word bigrams, CER = character error rate (lower is better). "
         "Brackets: 95% bootstrap CI (1,000 resamples).", ""]
    for direction in ("std2dia", "dia2std"):
        rows = [(m, p) for m, p in systems if m["direction"] == direction]
        if not rows:
            continue
        src, tgt = sides(direction)
        rel_refs = [relaxed(r[tgt]) for r in test]
        L += [f"## {DIR_LABEL[direction].format(d=dname)}", "",
              "| system | how | BLEU | chrF++ | CER ↓ | exact | BLEU / chrF++ without ঁ | cost / time |",
              "|---|---|---|---|---|---|---|---|"]
        for m, p in sorted(rows, key=lambda x: -x[0]["test"]["chrf++"]):
            t = m["test"]
            rel_h = [relaxed(p.get(r["idx"], "")) for r in test]
            rel = (f"{sacrebleu.corpus_bleu(rel_h, [rel_refs]).score:.1f} / "
                   f"{sacrebleu.corpus_chrf(rel_h, [rel_refs], word_order=2).score:.1f}")
            if m["kind"] == "fine-tuned":
                size = (f"LoRA r{m['settings']['lora_r']} on {m['params'] / 1e6:.0f}M ({m['trainable_params'] / 1e6:.0f}M trainable)"
                        if m.get("method") == "lora" else f"full fine-tune, {m['params'] / 1e6:.0f}M params")
                how = f"{size}, best epoch {m['best_epoch']}/{m['epochs_run']}, beam {m['settings']['beams']}"
                extra = f"train {m['train_s'] / 60:.1f} min on {m['device']}"
            else:
                how = f"{m['k']} retrieved examples, thinking `{m['api']['reasoning_effort']}`, temp {m['api']['temperature']}"
                fails = sum(m["failures"].values())
                extra = f"${m['cost_usd']:.3f} ({m['calls']} calls, {m['mean_tokens']['reasoning_tokens']:.0f} reasoning tok/call)" + (f", {fails} failed" if fails else "")
            L.append(f"| **{m['system']}** | {how} | {t['bleu']:.1f} [{t['bleu_ci95'][0]:.1f}–{t['bleu_ci95'][1]:.1f}] | "
                     f"{t['chrf++']:.1f} [{t['chrf++_ci95'][0]:.1f}–{t['chrf++_ci95'][1]:.1f}] | {t['cer']:.1f} | {t['exact']:.1f}% | {rel} | {extra} |")
        L.append("")
        # ROUGE (recomputed from predictions, so older runs get it too)
        L += ["ROUGE F1 (sentence-level mean, whitespace tokens, no stemming; 95% bootstrap CI):", "",
              "| system | ROUGE-1 | ROUGE-2 | ROUGE-L |", "|---|---|---|---|"]
        rg = {}
        for m, p in rows:
            rg[m["system"]] = rouge([p.get(r["idx"], "") for r in test], [r[tgt] for r in test])
        for name, v in sorted(rg.items(), key=lambda kv: -kv[1]["rougeL"]):
            L.append(f"| **{name}** | " + " | ".join(f"{v[k]:.1f} [{v[k + '_ci95'][0]:.1f}–{v[k + '_ci95'][1]:.1f}]"
                                                   for k in ("rouge1", "rouge2", "rougeL")) + " |")
        L.append("")
        # paired comparison: best API system vs each fine-tuned system
        refs = [normalize(r[tgt]) for r in test]
        api = [(m, p) for m, p in rows if m["kind"] != "fine-tuned"]
        ft = [(m, p) for m, p in rows if m["kind"] == "fine-tuned"]
        for ma, pa in api:
            ha = [normalize(pa.get(r["idx"], "")) for r in test]
            for mb, pb in ft:
                hb = [normalize(pb.get(r["idx"], "")) for r in test]
                d, lo, hi, p = paired_delta(ha, hb, refs)
                L.append(f"* chrF++ {ma['system']} − {mb['system']}: **{d:+.1f}** [95% CI {lo:+.1f} to {hi:+.1f}]"
                         f"{'; significant' if lo > 0 or hi < 0 else '; not significant'} (paired bootstrap, p≈{min(p, 1 - p) * 2:.3f})")
        L.append("")
        if direction == "std2dia" and dialect == "chittagong":  # pronoun lexicon is Chittagonian-only
            ref_rows = [{"src": r[src], "hyp": r[tgt]} for r in test]
            pk = person_check(ref_rows)
            L += ["**Meaning check: is the speaker's person kept?** (rough regex lexicons; surface metrics miss this)", "",
                  "| output | 'you' kept | 'you' flipped to I/my | I/my invented where source has no pronoun |", "|---|---|---|---|",
                  f"| *reference* | {pk[0]:.0f}% of {pk[2]} | {pk[1]} | {pk[3]:.0f}% of {pk[4]} |"]
            for m, p in rows:
                k = person_check([{"src": r[src], "hyp": p.get(r["idx"], "")} for r in test])
                L.append(f"| {m['system']} | {k[0]:.0f}% | {k[1]} | {k[3]:.0f}% |")
            L.append("")
        # samples
        names = [m["system"] for m, _ in rows]
        L += [f"### Samples ({direction})", "", "| # | source | reference | " + " | ".join(names) + " |",
              "|---|---|---|" + "---|" * len(names)]
        for r in test[:: max(1, len(test) // 10)][:10]:
            L.append(f"| {r['idx']} | {r[src]} | {r[tgt]} | " + " | ".join(p.get(r["idx"], "–") for _, p in rows) + " |")
        L.append("")
    cb = candrabindu_rates(cfg, dialect)
    L += ["## Notes", "",
          f"* **Spelling mismatch in the test references.** Sentences containing candrabindu (ঁ) on the {dname} side: "
          f"train {cb['train']:.1f}%, validation {cb['val']:.1f}%, test {cb['test']:.1f}%. Systems learn ঁ spellings "
          "(আঁর, তুঁই) from train/validation, but the test references never use them, so every system loses points "
          "on Standard → dialect for spelling alone. The 'without ঁ' column removes it from both sides.",
          f"* Normaliser: {systems[0][0]['normalizer'] if systems else '–'}. The official csebuetnlp normalizer was not installed "
          "(pip install from GitHub was blocked in this session); the fallback is Unicode NFKC + whitespace cleanup, "
          "which matches the BanglaT5 vocabulary's nukta form.",
          "* Fine-tuning (all fine-tuned systems): AdamW, linear warmup 10% then decay, batch 32, max 40 epochs, early "
          "stopping on validation chrF++ (patience 6), seed 2027. BanglaT5: full fine-tune, fp32 weights + bf16 autocast, "
          "lr 3e-4 (base) / 5e-4 (small). TigerLLM: LoRA r16/α32 on all attention + MLP projections, base frozen in bf16, "
          "lr 2e-4, chat-template prompt, loss on the answer only, first answer line kept. "
          "Gemini examples come from the same train split the fine-tuned models saw.",
          "* Gemini scores are single-sample (temperature 1.0, seed 2027 sent); fine-tuned scores are single-seed runs.", ""]
    out = cfg.path("reports_dir") / f"vashantor_{dialect}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out, "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dialect", default="chittagong")
    ap.add_argument("--config")
    a = ap.parse_args()
    out, text = build(load_config(a.config), a.dialect)
    print(text + f"\n-> {out}")


if __name__ == "__main__":
    main()
