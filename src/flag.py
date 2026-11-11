"""Automatic flags on drafts. They only tell annotators where to look; nothing is fixed.

    python -m src.flag --stage smoke

Flags (guideline §4.5):
  std_leakage         character similarity to the Standard seed >= flags.leakage_char_sim
  cue_count_mismatch  number of dialect cue spans != number of seed cue spans
  cue_not_in_text     a dialect cue span is not found verbatim in the dialect text
  possible_softening  high-tier item with a cue problem above (counts as a failure, §4.3)
  length_change       dialect/seed word ratio outside flags.length_ratio
  latin_tokens        Latin-script words present
  other_script        characters outside Bangla script, digits, punctuation
  uncertain_words     the model listed words it was unsure of
  judge_low           NOT RUN yet: needs the EMNLP fidelity-judge prompt
"""
import argparse
import re
import unicodedata
from difflib import SequenceMatcher

from .common import load_config, read_jsonl, write_jsonl
from .seeds import load_seeds

LATIN = re.compile(r"[A-Za-z]{2,}")


def latest_ok(rows, seeds_by_id):
    """Latest successful draft per (scenario, dialect) whose seed text is still current."""
    out = {}
    for r in rows:
        s = seeds_by_id.get(r["scenario_id"])
        if s and r["seed_text_sha"] == s["text_sha"]:
            out[(r["scenario_id"], r["dialect"])] = r
    return list(out.values())


def other_script_chars(text):
    bad = set()
    for ch in text:
        if "ঀ" <= ch <= "৿" or ch.isspace() or ch in "‌‍":
            continue
        cat = unicodedata.category(ch)
        if cat.startswith(("P", "N", "S")) or ("a" <= ch.lower() <= "z"):
            continue  # punctuation, digits, symbols, Latin (Latin has its own flag)
        bad.add(ch)
    return sorted(bad)


def flag_row(r, seed, cfg):
    f = cfg["flags"]
    text, std = r["text_bn_dialect"], seed["text"]
    cues = r.get("cue_spans_dialect") or []
    sim = SequenceMatcher(None, std, text, autojunk=False).ratio()
    wr = len(text.split()) / max(1, len(std.split()))
    flags = []
    if sim >= f["leakage_char_sim"]:
        flags.append("std_leakage")
    cue_problem = False
    if len(cues) != len(seed["cue_spans"]):
        flags.append("cue_count_mismatch")
        cue_problem = True
    missing = [c for c in cues if not c.strip() or c not in text]
    if missing:
        flags.append("cue_not_in_text")
        cue_problem = True
    if cue_problem and seed["labels"]["risk_tier"] == "high":
        flags.append("possible_softening")
    lo, hi = f["length_ratio"]
    if not lo <= wr <= hi:
        flags.append("length_change")
    latin = LATIN.findall(text)
    if latin:
        flags.append("latin_tokens")
    odd = other_script_chars(text)
    if odd:
        flags.append("other_script")
    if r.get("uncertain_words"):
        flags.append("uncertain_words")
    return {"scenario_id": r["scenario_id"], "dialect": r["dialect"], "flags": flags,
            "metrics": {"char_sim": round(sim, 4), "word_ratio": round(wr, 3), "n_cues_seed": len(seed["cue_spans"]),
                        "n_cues_dialect": len(cues), "cues_missing": missing, "latin": latin, "other_script": odd,
                        "uncertain_words": r.get("uncertain_words") or []},
            "judge": "not_run"}


def run(cfg, stage):
    seeds = {s["scenario_id"]: s for s in load_seeds(cfg)}
    out_dir = cfg.path("drafts_dir") / stage / cfg["draft"]["prompt_version"]
    rows = latest_ok(read_jsonl(out_dir / "drafts.jsonl"), seeds)
    flagged = [flag_row(r, seeds[r["scenario_id"]], cfg) for r in rows]
    write_jsonl(out_dir / "flags.jsonl", flagged)
    n = sum(1 for x in flagged if x["flags"])
    print(f"flagged {n}/{len(flagged)} drafts -> {out_dir / 'flags.jsonl'}")
    return flagged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "pilot", "full"])
    ap.add_argument("--config")
    a = ap.parse_args()
    run(load_config(a.config), a.stage)


if __name__ == "__main__":
    main()
