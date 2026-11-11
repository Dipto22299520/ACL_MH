"""Split the parallel corpora once, by pair: R (RAG index), T (D-LoRA training), val.

    python -m src.split            # refuses until split.r_ratio and corpora.sources are set

Rules (guideline §4.2):
  * no pair in both R and T; Vashantor validation rows form `val` on their own
  * pairs whose text overlaps any seed scenario (word n-grams) are excluded and reported
  * assignment is deterministic: sort by sha256(random_seed | pair_id), first r_ratio -> R
  * files carry pair IDs and text hashes; a manifest records seed, ratio, counts, file hashes
"""
import argparse
import csv
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl

from .common import load_config, now_iso, sha256_file, sha256_text, write_json, write_jsonl
from .seeds import load_seeds

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[।॥,.!?;:\"'()\[\]{}\-–—…‘’“”]")


def norm(s):
    return _WS.sub(" ", str(s or "")).strip()


def words(s):
    return _PUNCT.sub(" ", norm(s)).split()


def ngrams(s, n):
    w = words(s)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def _read_rows(path, fmt):
    if fmt in ("csv", "tsv"):
        with open(path, encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f, delimiter="\t" if fmt == "tsv" else ",")
    elif fmt == "jsonl":
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    elif fmt == "xlsx":
        ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
        it = ws.iter_rows(values_only=True)
        header = [str(h).strip() for h in next(it)]
        for r in it:
            yield dict(zip(header, r))
    else:
        raise ValueError(f"unknown format {fmt}")


def load_pairs(cfg):
    pairs, file_hashes = [], {}
    for src in cfg["corpora"]["sources"]:
        files = sorted(glob.glob(str(cfg.root / src["path"])))
        if not files:
            raise FileNotFoundError(f"corpus source {src['name']}: no files match {src['path']}")
        for fp in files:
            file_hashes[str(Path(fp).relative_to(cfg.root))] = sha256_file(fp)
            for row in _read_rows(fp, src["format"]):
                std = norm(row.get(src["standard_col"]))
                dia = norm(row.get(src["dialect_col_text"]))
                code = src.get("dialect") or norm(row.get(src["dialect_col"])).lower()
                if not std or not dia or not code:
                    continue
                part = "val" if src.get("part_col") and norm(row.get(src["part_col"])) == src.get("val_value") else "pool"
                pairs.append({"dialect": code, "standard": std, "dialect_text": dia,
                              "source": src["name"], "pool": part})
    # dedupe exact pairs, keep first
    seen, out = set(), []
    for p in pairs:
        key = (p["dialect"], p["standard"], p["dialect_text"])
        if key in seen:
            continue
        seen.add(key)
        p["pair_id"] = f"{p['dialect'][:4]}_{sha256_text('|'.join(key))[:12]}"
        p["text_sha"] = sha256_text(p["standard"] + "\n" + p["dialect_text"])
        out.append(p)
    return out, file_hashes, len(pairs) - len(out)


def seed_overlap(pairs, seeds, n, min_hits):
    seed_grams = {s["scenario_id"]: ngrams(s["text"], n) for s in seeds}
    hits = []
    for p in pairs:
        g = ngrams(p["standard"], n) | ngrams(p["dialect_text"], n)
        for sid, sg in seed_grams.items():
            shared = g & sg
            if len(shared) >= min_hits:
                hits.append({"pair_id": p["pair_id"], "scenario_id": sid, "n_shared": len(shared),
                             "example": " ".join(next(iter(shared)))})
    return hits


def assign(pairs, r_ratio, seed):
    by_dialect = defaultdict(list)
    for p in pairs:
        by_dialect[p["dialect"]].append(p)
    for d, ps in by_dialect.items():
        ps.sort(key=lambda p: sha256_text(f"{seed}|{p['pair_id']}"))
        n_r = round(len(ps) * r_ratio)
        for i, p in enumerate(ps):
            p["part"] = "R" if i < n_r else "T"
    return pairs


def run(cfg):
    r_ratio = cfg["split"]["r_ratio"]
    if r_ratio is None:
        raise SystemExit("split.r_ratio is null. The owner must choose the R/T ratio first (guideline §4.2).")
    if not cfg["corpora"]["sources"]:
        raise SystemExit("corpora.sources is empty. Add the Vashantor and in-house corpus files to config.yaml.")
    pairs, file_hashes, n_dup = load_pairs(cfg)
    seeds = load_seeds(cfg)
    hits = seed_overlap(pairs, seeds, cfg["split"]["overlap_ngram"], cfg["split"]["overlap_min_hits"])
    excluded = {h["pair_id"] for h in hits}
    val = [dict(p, part="val") for p in pairs if p["pool"] == "val" and p["pair_id"] not in excluded]
    pool = [p for p in pairs if p["pool"] == "pool" and p["pair_id"] not in excluded]
    assign(pool, r_ratio, cfg["random_seed"])
    out_dir = cfg.path("split_dir")
    parts = {"R": [p for p in pool if p["part"] == "R"], "T": [p for p in pool if p["part"] == "T"], "val": val}
    assert not ({p["pair_id"] for p in parts["R"]} & {p["pair_id"] for p in parts["T"]}), "R/T overlap"
    for name, rows in parts.items():
        write_jsonl(out_dir / f"{name}.jsonl", [{k: p[k] for k in ("pair_id", "dialect", "standard", "dialect_text",
                                                                     "source", "part", "text_sha")} for p in rows])
    write_jsonl(out_dir / "seed_overlap_excluded.jsonl", hits)
    counts = {name: dict(Counter(p["dialect"] for p in rows)) for name, rows in parts.items()}
    manifest = {"created": now_iso(), "random_seed": cfg["random_seed"], "r_ratio": r_ratio,
                "overlap_ngram": cfg["split"]["overlap_ngram"], "n_duplicates_dropped": n_dup,
                "n_excluded_seed_overlap": len(excluded), "counts": counts, "corpus_files": file_hashes,
                "part_file_sha256": {n: sha256_file(out_dir / f"{n}.jsonl") for n in parts}}
    write_json(out_dir / "split_manifest.json", manifest)
    dialects = sorted({p["dialect"] for p in pairs})
    lines = ["# Split report", "", f"Generated {manifest['created']}. r_ratio = {r_ratio}, seed = {cfg['random_seed']}.", "",
             "| dialect | R | T | val |", "|---|---|---|---|"]
    lines += [f"| {d} | {counts['R'].get(d, 0)} | {counts['T'].get(d, 0)} | {counts['val'].get(d, 0)} |" for d in dialects]
    lines += ["", f"* exact duplicates dropped: {n_dup}",
              f"* pairs excluded for seed overlap ({cfg['split']['overlap_ngram']}-gram): {len(excluded)}"]
    lines += [f"  * {h['pair_id']} ~ {h['scenario_id']} ({h['n_shared']} shared, e.g. '{h['example']}')" for h in hits[:50]]
    rep = cfg.path("reports_dir") / "split_report.md"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines) + f"\n\n-> {rep}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    run(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()
