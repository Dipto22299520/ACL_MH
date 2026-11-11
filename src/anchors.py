"""Anchor pairs: 3–5 fixed, owner-approved Part-R pairs per dialect (guideline §4.3).

    python -m src.anchors suggest --dialect chittagong   # -> data/anchors/candidates/chittagong.csv
    (owner opens the CSV and writes y in the `approve` column for 3–5 rows)
    python -m src.anchors approve --dialect chittagong   # -> data/anchors/chittagong.jsonl

Candidates are corpus pairs only; nothing is written or edited here. The ranking
favours first-person sentences about feelings, family, sleep, body or money, using
Standard-side keywords.
"""
import argparse
import csv

from .common import load_config, now_iso, write_jsonl
from .retrieve import load_part_r

FIRST_PERSON = ["আমি", "আমার", "আমাকে", "আমায়"]
TOPICS = ["মন", "কষ্ট", "ভয়", "চিন্তা", "দুঃখ", "কান্না", "রাগ", "একা", "ঘুম", "খাওয়া", "শরীর", "মাথা", "ব্যথা",
          "অসুখ", "টাকা", "ধার", "চাকরি", "মা", "বাবা", "আব্বা", "আম্মা", "ভাই", "বোন", "স্বামী", "বউ", "ছেলে", "মেয়ে",
          "পরিবার", "বাঁচ", "মরে", "ক্লান্ত"]


def score(std):
    w = std.split()
    fp = sum(1 for t in w if t in FIRST_PERSON)
    topic = sum(1 for t in TOPICS if t in std)
    return (2 * min(fp, 2) + min(topic, 4)) * (1 if 4 <= len(w) <= 25 else 0.3)


def suggest(cfg, dialect, n=40):
    pairs = load_part_r(cfg, dialect)
    if not pairs:
        raise SystemExit(f"no Part-R pairs for {dialect}; run `python -m src.split` first.")
    ranked = sorted(pairs, key=lambda p: (-score(p["standard"]), p["pair_id"]))[:n]
    out = cfg.path("anchors_dir") / "candidates" / f"{dialect}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["approve", "pair_id", "standard", "dialect_text", "score"])
        for p in ranked:
            w.writerow(["", p["pair_id"], p["standard"], p["dialect_text"], round(score(p["standard"]), 2)])
    print(f"{len(ranked)} candidates -> {out}\nMark 3–5 rows with y in `approve`, then run `approve`.")


def approve(cfg, dialect, approved_by):
    src = cfg.path("anchors_dir") / "candidates" / f"{dialect}.csv"
    with open(src, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["approve"].strip().lower() in ("y", "yes", "1")]
    if not 3 <= len(rows) <= 5:
        raise SystemExit(f"{len(rows)} rows approved; need 3–5.")
    r_ids = {p["pair_id"]: p for p in load_part_r(cfg, dialect)}
    out = []
    for r in rows:
        p = r_ids.get(r["pair_id"])
        if p is None:
            raise SystemExit(f"{r['pair_id']} is not in Part R for {dialect}.")
        out.append({**p, "approved_by": approved_by, "approved_at": now_iso()})  # text from Part R, not the CSV
    write_jsonl(cfg.path("anchors_dir") / f"{dialect}.jsonl", out)
    print(f"{len(out)} anchors approved for {dialect}.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["suggest", "approve"])
    ap.add_argument("--dialect", required=True)
    ap.add_argument("--approved-by", default="owner")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    suggest(cfg, a.dialect) if a.cmd == "suggest" else approve(cfg, a.dialect, a.approved_by)


if __name__ == "__main__":
    main()
