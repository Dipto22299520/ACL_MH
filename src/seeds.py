"""Load the seed workbook, export seeds.jsonl, and write an inspection report.

    python -m src.seeds export    # xlsx -> data/seeds/seeds.jsonl
    python -m src.seeds inspect   # counts, gaps, issues -> reports/seed_inspect.md

Rules (guideline §2.1):
  * input text = text_bn_edited when native_edit_status == "edited", else text_bn_standard
  * a filled clinician_* column overrides the draft label
  * seed text and labels are never modified here
"""
import argparse
from collections import Counter

import openpyxl

from .common import load_config, now_iso, read_jsonl, sha256_file, sha256_text, write_jsonl

LABEL_OVERRIDES = {  # effective label <- clinician column
    "risk_tier": "clinician_risk_tier",
    "cssrs_basis": "clinician_cssrs_basis",
    "condition": "clinician_condition",
    "severity_band": "clinician_severity",
    "referral": "clinician_referral",
}
CONTEXT = ["setting", "age_band", "gender", "location", "substance"]


def _clean(v):
    if v is None:
        return None
    v = str(v).strip()
    return v or None


def read_workbook(cfg):
    path = cfg.path("seed_xlsx")
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb[cfg["seeds"]["sheet"]]
    rows = list(ws.iter_rows(values_only=True))
    header = [str(h).strip() for h in rows[0]]
    recs = [dict(zip(header, r)) for r in rows[1:] if any(v is not None for v in r)]
    return recs, sha256_file(path)


def to_seed(rec, file_sha):
    edited = (_clean(rec.get("native_edit_status")) or "").lower() == "edited"
    text = _clean(rec["text_bn_edited"]) if edited else _clean(rec["text_bn_standard"])
    labels, overridden = {}, []
    for label, ccol in LABEL_OVERRIDES.items():
        cval = _clean(rec.get(ccol))
        labels[label] = cval or _clean(rec.get(label))
        if cval:
            overridden.append(label)
    labels["cue_type"] = _clean(rec.get("cue_type"))
    labels["severity_scale"] = _clean(rec.get("severity_scale"))
    cues = [c.strip() for c in (_clean(rec.get("cue_spans")) or "").split("|") if c.strip()]
    return {
        "scenario_id": _clean(rec["scenario_id"]),
        "triplet_id": _clean(rec["triplet_id"]),
        "text": text,
        "text_source": "text_bn_edited" if edited else "text_bn_standard",
        "text_sha": sha256_text(text or ""),
        "gloss_en": _clean(rec.get("gloss_en")),
        "cue_spans": cues,
        "labels": labels,
        "labels_overridden_by_clinician": overridden,
        "context": {k: _clean(rec.get(k)) for k in CONTEXT},
        "clinician_status": _clean(rec.get("clinician_status")),
        "native_edit_status": _clean(rec.get("native_edit_status")),
        "source_file_sha": file_sha,
    }


def export(cfg):
    recs, file_sha = read_workbook(cfg)
    seeds = [to_seed(r, file_sha) for r in recs]
    write_jsonl(cfg.path("seeds_jsonl"), seeds)
    print(f"exported {len(seeds)} seeds -> {cfg.path('seeds_jsonl')} (xlsx sha256 {file_sha[:12]})")
    return seeds


def load_seeds(cfg, refresh_if_stale=True):
    """Seeds from seeds.jsonl; re-export when the xlsx changed since the last export."""
    seeds = read_jsonl(cfg.path("seeds_jsonl"))
    if not seeds or (refresh_if_stale and seeds[0]["source_file_sha"] != sha256_file(cfg.path("seed_xlsx"))):
        seeds = export(cfg)
    return seeds


def find_issues(seeds, cfg):
    issues = []
    ids = [s["scenario_id"] for s in seeds]
    if len(ids) != len(set(ids)):
        dup = [i for i, n in Counter(ids).items() if n > 1]
        issues.append(f"duplicate scenario_id: {dup}")
    exp = cfg["seeds"]["expected_count"]
    drop = cfg["seeds"]["drop_ids"]
    if len(seeds) - len(drop) != exp:
        issues.append(f"{len(seeds)} seeds, drop_ids={drop or '[]'} -> {len(seeds) - len(drop)}, plan says {exp}. "
                      "Owner must pick which row(s) to drop (seeds.drop_ids).")
    trip = Counter(s["triplet_id"] for s in seeds)
    bad = {t: n for t, n in trip.items() if n != 3}
    if bad:
        issues.append(f"triplets without exactly 3 rows: {bad}")
    for s in seeds:
        if not s["text"]:
            issues.append(f"{s['scenario_id']}: empty text")
            continue
        if not s["cue_spans"]:
            issues.append(f"{s['scenario_id']}: no cue spans")
        for c in s["cue_spans"]:
            if c not in s["text"]:
                issues.append(f"{s['scenario_id']}: cue span not found verbatim in {s['text_source']}: {c!r}")
    pend_c = sum(1 for s in seeds if s["clinician_status"] == "pending")
    pend_n = sum(1 for s in seeds if s["native_edit_status"] == "pending")
    if pend_c:
        issues.append(f"clinician_status pending for {pend_c}/{len(seeds)} rows: labels are drafts, full run must wait (§4.5)")
    if pend_n:
        issues.append(f"native_edit_status pending for {pend_n}/{len(seeds)} rows: seed text may still change (§4.5)")
    return issues


def _table(counter_2d, rows, cols):
    out = ["| | " + " | ".join(cols) + " | total |", "|" + "---|" * (len(cols) + 2)]
    for r in rows:
        vals = [counter_2d.get((r, c), 0) for c in cols]
        out.append(f"| {r} | " + " | ".join(map(str, vals)) + f" | {sum(vals)} |")
    return "\n".join(out)


def inspect(cfg):
    seeds = load_seeds(cfg)
    tiers = ["low", "mid", "high"]
    conds = sorted({s["labels"]["condition"] for s in seeds})
    cxt = Counter((s["labels"]["condition"], s["labels"]["risk_tier"]) for s in seeds)
    cue = Counter((s["labels"]["cue_type"], s["labels"]["risk_tier"]) for s in seeds)
    words = {t: [len(s["text"].split()) for s in seeds if s["labels"]["risk_tier"] == t] for t in tiers}
    lines = [
        "# Seed inspection", "",
        f"Generated {now_iso()} from `{cfg['paths']['seed_xlsx']}` (sha256 `{seeds[0]['source_file_sha'][:16]}`).", "",
        f"* scenarios: **{len(seeds)}**, triplets: **{len({s['triplet_id'] for s in seeds})}**, "
        f"settings: {len({s['context']['setting'] for s in seeds})}",
        f"* text source: {dict(Counter(s['text_source'] for s in seeds))}",
        f"* clinician_status: {dict(Counter(s['clinician_status'] for s in seeds))}",
        f"* native_edit_status: {dict(Counter(s['native_edit_status'] for s in seeds))}",
        f"* labels overridden by clinician: {sum(1 for s in seeds if s['labels_overridden_by_clinician'])}", "",
        "## Condition x risk tier", "", _table(cxt, conds, tiers), "",
        "## Cue type x risk tier", "", _table(cue, ["explicit", "hinted"], tiers), "",
        "## Referral", "", str(dict(Counter(s["labels"]["referral"] for s in seeds))), "",
        "## C-SSRS basis", "", str(dict(Counter(s["labels"]["cssrs_basis"] for s in seeds))), "",
        "## Length (words) by tier", "",
        "| tier | min | mean | max |", "|---|---|---|---|",
    ]
    for t in tiers:
        w = words[t]
        lines.append(f"| {t} | {min(w)} | {sum(w) / len(w):.1f} | {max(w)} |")
    lines += ["", "## Context", ""]
    for k in ("age_band", "gender", "location"):
        lines.append(f"* {k}: {dict(Counter(s['context'][k] for s in seeds))}")
    issues = find_issues(seeds, cfg)
    lines += ["", "## Issues", ""] + ([f"* {i}" for i in issues] or ["* none"])
    out = cfg.path("reports_dir") / "seed_inspect.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "inspect"])
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    export(cfg) if a.cmd == "export" else inspect(cfg)


if __name__ == "__main__":
    main()
