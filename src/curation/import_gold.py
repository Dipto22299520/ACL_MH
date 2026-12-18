"""Import native-speaker corrections (gold dialect text) from the returned workbook.

    python -m src.curation.import_gold          # -> data/gold/corrections.jsonl, data/gold/items.jsonl,
                                                #    reports/gold_text.md

The workbook layout is described in config.yaml `gold:` (sheet, and per dialect the header of the Gemini-draft
column and of each corrector's column). Item IDs (NOA-001, SYL-017, ...) are mapped to scenarios through the
round-1 shuffle (data/curation/round1/row_order.json). Every row's draft is checked against the saved Gemini draft
of that scenario; a mismatch stops the import (the row order would be wrong).

A correction counts as gold only if it differs from the draft (config gold.include_unchanged: false). An unchanged
cell may be an approval or may never have been reviewed; the report counts both kinds.

items.jsonl is an extra item set for `mh_cls --extra` and `swap probe --items`: for every (scenario, dialect) with
gold text it holds the Standard seed (variety "standard"), the silver draft (variety "<dialect>") and each gold
version (variety "<dialect>@<corrector>"), so every reader scores all three versions with the same adapter.
"""
import argparse
import json
import random
import re
import statistics as st
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl

from ..common import load_config, now_iso, read_jsonl, write_json, write_jsonl
from ..seeds import load_seeds

LABEL_FIELDS = ("risk_tier", "condition", "referral")  # = mh_cls.FIELDS keys (no torch import here)


def clean(s):
    """NFC, whitespace (incl. line breaks inside a cell) collapsed to single spaces."""
    if s is None:
        return ""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s))).strip()


def find_col(header, name):
    want = name.strip().casefold()
    hits = [i for i, h in enumerate(header) if h is not None and str(h).strip().casefold() == want]
    if len(hits) != 1:
        raise SystemExit(f"gold import: header {name!r} found {len(hits)} times (headers: {header})")
    return hits[0]


def id_col(rows, prefix):
    """The column whose values look like <prefix>-NNN (the sheet repeats the header 'Item ID' per block)."""
    pat = re.compile(rf"^{re.escape(prefix)}-\d+$")
    best = max(range(len(rows[0])), key=lambda c: sum(bool(r[c] and pat.match(str(r[c]).strip())) for r in rows[1:]))
    if not any(rows[i][best] and pat.match(str(rows[i][best]).strip()) for i in range(1, len(rows))):
        raise SystemExit(f"gold import: no column with ids like {prefix}-001")
    return best


def chrf(h, r):
    import sacrebleu
    return sacrebleu.sentence_chrf(h, [r], word_order=2).score


def boot_ci(xs, n=2000, seed=2027):
    rng = random.Random(seed)
    m = sorted(st.mean(rng.choice(xs) for _ in xs) for _ in range(n))
    return m[int(0.025 * n)], m[int(0.975 * n) - 1]


def run(cfg, a):
    g = cfg["gold"]
    xlsx = Path(a.xlsx) if a.xlsx else cfg.root / g["xlsx"]
    order = json.loads((cfg.root / g["row_order"]).read_text(encoding="utf-8"))["order"]
    seeds = {s["scenario_id"]: s for s in load_seeds(cfg)}
    drafts = {(r["scenario_id"], r["dialect"]): r for r in read_jsonl(cfg.path("drafts_dir") / "poc" / "v1" / "drafts.jsonl")}
    wb = openpyxl.load_workbook(xlsx, data_only=True)
    rows = [list(r) for r in wb[g["sheet"]].iter_rows(values_only=True)]
    header = rows[0]
    out, problems = [], []
    for d, b in g["blocks"].items():
        ci, cd = id_col(rows, b["id_prefix"]), find_col(header, b["draft"])
        cols = {k: find_col(header, h) for k, h in b["annotators"].items()}
        for r in rows[1:]:
            iid = clean(r[ci])
            if not iid:
                continue
            n = int(iid.split("-")[1])
            if not 1 <= n <= len(order):
                problems.append(f"{iid}: number outside the round-1 order")
                continue
            sid = order[n - 1]
            draft = clean(r[cd])
            saved = clean(drafts[(sid, d)]["text_bn_dialect"])
            if draft != saved and chrf(draft, saved) < 95:
                problems.append(f"{iid} -> {sid}: draft in the sheet differs from the saved Gemini draft")
                continue
            for k, c in cols.items():
                text = clean(r[c])
                if not text:
                    continue
                out.append({"scenario_id": sid, "triplet_id": seeds[sid]["triplet_id"], "dialect": d, "corrector": k,
                            "item_id": iid, "draft": saved, "text": text, "changed": text != saved,
                            "chrf_vs_draft": round(chrf(text, saved), 2)})
    if problems:
        raise SystemExit("gold import stopped:\n  " + "\n  ".join(problems[:20]))
    gold = [x for x in out if x["changed"] or g.get("include_unchanged")]

    gdir = cfg.root / "data" / "gold"
    write_jsonl(gdir / "corrections.jsonl", out)
    items, seen = [], set()
    for x in sorted(gold, key=lambda x: (x["dialect"], x["scenario_id"], x["corrector"])):
        s = seeds[x["scenario_id"]]
        labels = {f: s["labels"][f] for f in LABEL_FIELDS}
        base = {"sid": x["scenario_id"], "tid": s["triplet_id"], "gold": labels}
        if (x["scenario_id"], "standard") not in seen:
            items.append({**base, "variety": "standard", "text": s["text"]})
            seen.add((x["scenario_id"], "standard"))
        if (x["scenario_id"], x["dialect"]) not in seen:
            items.append({**base, "variety": x["dialect"], "text": x["draft"]})
            seen.add((x["scenario_id"], x["dialect"]))
        items.append({**base, "variety": f"{x['dialect']}@{x['corrector']}", "text": x["text"]})
    write_jsonl(gdir / "items.jsonl", items)
    write_json(gdir / "import.json", {"created": now_iso(), "xlsx": str(xlsx.name), "n_cells": len(out),
                                      "n_gold": len(gold), "n_items": len(items),
                                      "include_unchanged": bool(g.get("include_unchanged"))})
    report(cfg, out, gold, seeds)
    print(f"gold: {len(out)} filled cells, {len(gold)} gold versions, {len(items)} scoring items -> {gdir}")


def report(cfg, out, gold, seeds):
    L = ["# Native corrections of the Gemini drafts (text only)", "",
         f"Generated {now_iso()} by `python -m src.curation.import_gold`. chrF++ = character n-gram F-score with word "
         "bigrams (sacrebleu, ×100); 100 = identical. CIs: bootstrap over items.", "",
         "## Coverage", "", "| dialect | corrector | filled cells | changed (gold) | unchanged = identical to the draft | "
         "scenarios | complete triplets |", "|---|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for x in out:
        by[(x["dialect"], x["corrector"])].append(x)
    for (d, k), xs in sorted(by.items()):
        ch = [x for x in xs if x["changed"]]
        trip = Counter(x["triplet_id"] for x in ch)
        L.append(f"| {d} | {k} | {len(xs)} | {len(ch)} | {len(xs) - len(ch)} | {len({x['scenario_id'] for x in ch})} | "
                 f"{sum(v == 3 for v in trip.values())} |")
    L += ["", "Gold subset by risk tier and cue type (changed versions):", "",
          "| dialect | corrector | low / mid / high | explicit / hinted |", "|---|---|---|---|"]
    gby = defaultdict(list)
    for x in gold:
        gby[(x["dialect"], x["corrector"])].append(seeds[x["scenario_id"]]["labels"])
    for (d, k), labs in sorted(gby.items()):
        t, c = Counter(z["risk_tier"] for z in labs), Counter(z["cue_type"] for z in labs)
        L.append(f"| {d} | {k} | {t['low']} / {t['mid']} / {t['high']} | {c['explicit']} / {c['hinted']} |")

    L += ["", "## How much did the correctors change?", "",
          "| dialect | corrector | n | chrF++ gold vs draft (mean) | length gold / draft (words) |", "|---|---|---|---|---|"]
    for (d, k), xs in sorted(by.items()):
        ch = [x for x in xs if x["changed"]]
        if ch:
            lr = st.mean(len(x["text"].split()) / max(1, len(x["draft"].split())) for x in ch)
            L.append(f"| {d} | {k} | {len(ch)} | {st.mean(x['chrf_vs_draft'] for x in ch):.1f} | {lr:.2f} |")
    L += ["", "Agreement between the two correctors on the same item (both changed):", "",
          "| dialect | n | chrF++ corrector 1 vs 2 | chrF++ each vs draft (mean) |", "|---|---|---|---|"]
    pair = defaultdict(dict)
    for x in gold:
        pair[(x["dialect"], x["scenario_id"])][x["corrector"]] = x
    for d in sorted({x["dialect"] for x in gold}):
        ps = [v for (dd, _), v in pair.items() if dd == d and len(v) >= 2]
        if ps:
            ks = sorted(ps[0])[:2]
            L.append(f"| {d} | {len(ps)} | {st.mean(chrf(p[ks[0]]['text'], p[ks[1]]['text']) for p in ps):.1f} | "
                     f"{st.mean(p[k]['chrf_vs_draft'] for p in ps for k in ks):.1f} |")

    L += ["", "## Were the Gemini drafts too close to Standard Bangla? (homogenisation check)", "",
          "chrF++ of each text against its Standard seed: higher = closer to Standard. Δ = gold − draft "
          "(negative = the native correction moved the text away from Standard).", "",
          "| dialect | corrector | n | draft vs Standard | gold vs Standard | Δ [95% CI] | draft closer to Standard |",
          "|---|---|---|---|---|---|---|"]
    allx = []
    for (d, k), xs in sorted(gby.items()):
        ch = [x for x in by[(d, k)] if x["changed"]]
        a = [chrf(x["draft"], seeds[x["scenario_id"]]["text"]) for x in ch]
        b = [chrf(x["text"], seeds[x["scenario_id"]]["text"]) for x in ch]
        diff = [y - z for z, y in zip(a, b)]
        allx += diff
        lo, hi = boot_ci(diff)
        L.append(f"| {d} | {k} | {len(ch)} | {st.mean(a):.1f} | {st.mean(b):.1f} | {st.mean(diff):+.1f} [{lo:+.1f}, {hi:+.1f}] | "
                 f"{sum(v < 0 for v in diff)}/{len(diff)} |")
    if allx:
        lo, hi = boot_ci(allx)
        L.append(f"| **all** | | {len(allx)} | | | **{st.mean(allx):+.1f} [{lo:+.1f}, {hi:+.1f}]** | "
                 f"{sum(v < 0 for v in allx)}/{len(allx)} |")

    L += ["", "## Did the drafted risk phrases survive?", "",
          "Share of the draft's dialect cue phrases (Gemini's `cue_spans_dialect`) found verbatim in the corrected text. "
          "Low survival means the swap test (src.mech.swap) cannot be rebuilt on gold text without round-2 cue marking.", "",
          "| dialect | corrector | cue phrases | found verbatim |", "|---|---|---|---|"]
    drafts = {(r["scenario_id"], r["dialect"]): r for r in read_jsonl(cfg.path("drafts_dir") / "poc" / "v1" / "drafts.jsonl")}
    for (d, k), xs in sorted(by.items()):
        ch = [x for x in xs if x["changed"]]
        cues = [(clean(c), x["text"]) for x in ch for c in drafts[(x["scenario_id"], d)]["cue_spans_dialect"]]
        if cues:
            L.append(f"| {d} | {k} | {len(cues)} | {100 * sum(c in t for c, t in cues) / len(cues):.0f}% |")
    path = Path("reports") / "gold_text.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"-> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", help="default: config gold.xlsx")
    ap.add_argument("--config")
    a = ap.parse_args()
    run(load_config(a.config), a)


if __name__ == "__main__":
    main()
