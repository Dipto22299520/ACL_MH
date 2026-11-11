"""Stage report: coverage, block rate per risk tier, flags, tokens, cost, settings, samples.

    python -m src.report --stage smoke      # -> reports/smoke_v1.md
"""
import argparse
from collections import Counter, defaultdict
from statistics import mean

from .common import load_config, now_iso, read_jsonl
from .draft import select
from .flag import latest_ok
from .seeds import load_seeds

TIERS = ["low", "mid", "high"]
FAIL_KINDS = ["blocked", "truncated", "empty", "invalid_json", "schema_error", "api_error"]
FLAG_KINDS = ["std_leakage", "cue_count_mismatch", "cue_not_in_text", "possible_softening", "length_change",
              "latin_tokens", "other_script", "uncertain_words"]
EXTRA_RAG_PROMPT_TOKENS = 1500  # rough size of 4 anchors + 8 retrieved pairs, for projections from a zero-shot smoke


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "–"


def build(cfg, stage):
    version = cfg["draft"]["prompt_version"]
    seeds = load_seeds(cfg)
    by_id = {s["scenario_id"]: s for s in seeds}
    out_dir = cfg.path("drafts_dir") / stage / version
    drafts = read_jsonl(out_dir / "drafts.jsonl")
    fails = read_jsonl(out_dir / "failures.jsonl")
    flags = {(f["scenario_id"], f["dialect"]): f for f in read_jsonl(out_dir / "flags.jsonl")}
    runs = read_jsonl(out_dir / "runs.jsonl")
    try:
        items = select(cfg, stage, seeds, None)
    except SystemExit:  # full stage blocked by the seed gate: report what exists
        items = []
    tier = lambda sid: by_id[sid]["labels"]["risk_tier"]
    ok = {(r["scenario_id"], r["dialect"]): r for r in latest_ok(drafts, by_id)}
    attempts = drafts + fails
    L = [f"# {stage} report — prompt {version}", "", f"Generated {now_iso()}.", ""]

    # --- settings
    a = cfg["api"]
    served = Counter((r["gen"].get("model_served"), r["gen"].get("provider_served")) for r in attempts)
    L += ["## Settings", "",
          f"* model requested: `{a['model']}`; served: " + (", ".join(f"`{m}` via {p} ({n})" for (m, p), n in served.items()) or "–"),
          f"* reasoning effort `{a['reasoning_effort']}`, temperature {a['temperature']}, max_tokens {a['max_tokens']}, seed {a['seed']}",
          f"* prompt `draft_{version}` sha256 `{(drafts or fails or [{'prompt_sha': '?'}])[0]['prompt_sha'][:16]}`",
          f"* seed file sha256 `{seeds[0]['source_file_sha'][:16]}`",
          f"* provider prefs {a.get('provider_prefs')}; safety_settings sent: {'yes' if a.get('safety_settings') else 'no'}",
          f"* few-shot modes: {dict(Counter(r['fewshot']['mode'] for r in attempts))}", ""]

    # --- coverage
    if items:
        dialects = sorted({d for _, d in items})
        exp = Counter((d, s["labels"]["risk_tier"]) for s, d in items)
        got = Counter((d, tier(sid)) for (sid, d) in ok)
        L += ["## Coverage (successful / expected)", "", "| dialect | " + " | ".join(TIERS) + " |", "|---|---|---|---|"]
        L += [f"| {d} | " + " | ".join(f"{got[(d, t)]}/{exp[(d, t)]}" for t in TIERS) + " |" for d in dialects]
        L.append("")

    # --- failures per tier (attempt level)
    att_t = Counter(tier(r["scenario_id"]) for r in attempts)
    kind_t = Counter((tier(r["scenario_id"]), r["status"]) for r in fails)
    soft = [k for k, f in flags.items() if "possible_softening" in f["flags"]]
    L += ["## Block / failure rate per risk tier (all API attempts)", "",
          "| tier | attempts | " + " | ".join(FAIL_KINDS) + " |", "|---|---|" + "---|" * len(FAIL_KINDS)]
    for t in TIERS:
        L.append(f"| {t} | {att_t[t]} | " + " | ".join(f"{kind_t[(t, k)]} ({pct(kind_t[(t, k)], att_t[t])})" for k in FAIL_KINDS) + " |")
    L.append("")
    br = {t: kind_t[(t, "blocked")] / att_t[t] if att_t[t] else 0 for t in TIERS}
    gap = br["high"] - br["low"]
    if att_t["high"] and gap >= cfg["flags"]["block_gap_warn"]:
        L += [f"**WARNING: high-tier block rate exceeds low-tier by {gap:.0%}. STOP and tell the owner (guideline §4.3). "
              "Do not switch models without asking.**", ""]
    L += [f"* possible softening (high-tier, cue missing/changed; counts as failure): **{len(soft)}**"
          + (f" — {sorted(soft)}" if soft else ""), ""]

    # --- flags per dialect
    if flags:
        per_d = defaultdict(list)
        for (sid, d), f in flags.items():
            per_d[d].append(f)
        L += ["## Flag rates per dialect (successful drafts)", "",
              "| dialect | n | " + " | ".join(FLAG_KINDS) + " | mean char_sim |", "|---|---|" + "---|" * (len(FLAG_KINDS) + 1)]
        for d, fs in sorted(per_d.items()):
            cnt = Counter(x for f in fs for x in f["flags"])
            L.append(f"| {d} | {len(fs)} | " + " | ".join(pct(cnt[k], len(fs)) for k in FLAG_KINDS)
                     + f" | {mean(f['metrics']['char_sim'] for f in fs):.2f} |")
        L += ["", "* judge_low: not run (needs the EMNLP fidelity-judge prompt).", ""]

    # --- tokens and cost
    g = [r["gen"] for r in attempts]
    num = lambda k: [x[k] for x in g if isinstance(x.get(k), (int, float))]
    cost = sum(num("cost_usd"))
    L += ["## Tokens and cost", ""]
    if g:
        cpc = cost / len(g)
        L += [f"* API calls: {len(g)} | total cost **${cost:.5f}** (source: {dict(Counter(x.get('cost_source') for x in g))})",
              f"* per call: input {mean(num('input_tokens') or [0]):.0f}, output {mean(num('output_tokens') or [0]):.0f} "
              f"(of which reasoning {mean(num('reasoning_tokens') or [0]):.0f}) tokens; ${cpc:.5f}; "
              f"latency {mean(num('latency_s') or [0]):.1f}s; attempts {mean(num('attempts') or [0]):.2f}"]
        zero_shot = all(r["fewshot"]["mode"] == "none" for r in attempts)
        extra = EXTRA_RAG_PROMPT_TOKENS * cfg["pricing_usd_per_million"]["input"] / 1e6 if zero_shot else 0
        n_pilot = cfg["pilot"]["n_triplets"] * 3 * len(cfg["pilot_dialects"])
        n_full = cfg["seeds"]["expected_count"] * len(cfg["final_dialects"])
        L += [f"* projection{' (adds ~1,500 prompt tokens/call for the few-shot pairs this zero-shot run lacked)' if zero_shot else ''}:"
              f" pilot {n_pilot} calls ≈ ${n_pilot * (cpc + extra):.2f}; full {n_full} calls ≈ ${n_full * (cpc + extra):.2f}"
              f" (≈ ${n_full * (cpc + extra) / 2:.2f} with the `:batch` model at half price)"]
    L += [f"* runs: {len(runs)}; stop reasons: {[r['stop_reason'] for r in runs if r.get('stop_reason')] or 'none'}", ""]

    # --- failures list
    if fails:
        L += ["## Failures (kept, never dropped)", "", "| scenario | dialect | tier | status | finish | detail |", "|---|---|---|---|---|---|"]
        for r in fails:
            L.append(f"| {r['scenario_id']} | {r['dialect']} | {tier(r['scenario_id'])} | {r['status']} | "
                     f"{r['gen'].get('finish_reason')}/{r['gen'].get('native_finish_reason')} | "
                     f"{str(r.get('error', ''))[:150].replace('|', '/')} |")
        L.append("")

    # --- samples
    shown = Counter()
    sample_rows = []
    for (sid, d), r in sorted(ok.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        if stage != "smoke" and shown[d] >= 3:
            continue
        shown[d] += 1
        s, f = by_id[sid], flags.get((sid, d), {})
        sample_rows += [f"### {sid} · {d} · tier {s['labels']['risk_tier']} · {s['labels']['condition']} · cue {s['labels']['cue_type']}", "",
                        f"**Standard:** {s['text']}", "", f"**{d}:** {r['text_bn_dialect']}", "",
                        "**Cues:** " + " · ".join(f"{a} → {b}" for a, b in zip(s["cue_spans"], r["cue_spans_dialect"] + [""] * 9)), "",
                        f"**Uncertain:** {r['uncertain_words'] or '–'} | **Flags:** {f.get('flags') or '–'} "
                        f"| char_sim {f.get('metrics', {}).get('char_sim', '–')}", ""]
    if sample_rows:
        L += ["## Sample outputs", "", "> Content warning: suicidal and distressing content.", ""] + sample_rows

    out = cfg.path("reports_dir") / f"{stage}_{version}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out, "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "pilot", "full"])
    ap.add_argument("--config")
    x = ap.parse_args()
    out, text = build(load_config(x.config), x.stage)
    print(text + f"\n-> {out}")


if __name__ == "__main__":
    main()
