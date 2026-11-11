"""Draft dialect versions of the seed scenarios (Gemini 3.1 Flash-Lite via OpenRouter).

    python -m src.draft --stage smoke                      # tiny, capped by budget.smoke_usd
    python -m src.draft --stage pilot --dry-run            # prompts + cost estimate, no API calls
    python -m src.draft --stage pilot --confirm-spend      # needs budget.pilot_usd set
    python -m src.draft --stage full  --confirm-spend      # needs budget.full_usd + final seeds

Options: --limit N (first N pending items), --dialects a,b (subset).

Resumable: successful items (same seed text hash + prompt hash) are never redone.
Failed items go to failures.jsonl and are retried on the next run (draft.retry_failed).
Rows store scenario_id only; labels are joined from the seed file at report time.
"""
import argparse
import json
import random
import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from string import Template

import jsonschema

from .common import append_jsonl, lib_versions, load_config, now_iso, read_jsonl, sha256_text, write_json
from .llm import BudgetExceeded, FatalAPIError, Ledger, OpenRouterClient, estimate_tokens
from .retrieve import FewShot, VashantorFewShot
from .seeds import load_seeds

SCHEMA = {
    "type": "object",
    "properties": {
        "text_bn_dialect": {"type": "string"},
        "cue_spans_dialect": {"type": "array", "items": {"type": "string"}},
        "uncertain_words": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["text_bn_dialect", "cue_spans_dialect", "uncertain_words"],
    "additionalProperties": False,
}
NO_EXAMPLES = ("(No example pairs in this smoke-test run. This output only tests the pipeline "
               "and will not be used as data.)")


# ---------------------------------------------------------------- prompt
def load_template(cfg, version):
    path = cfg.path("prompts_dir") / f"draft_{version}.txt"
    raw = path.read_text(encoding="utf-8")
    body = raw[raw.index("=== SYSTEM ==="):]
    sys_part, user_part = body.split("=== USER ===")
    system = sys_part.replace("=== SYSTEM ===", "", 1).strip()
    return system, user_part.strip(), sha256_text(raw)


def check_lock(cfg, version, sha, write=False):
    """A prompt version is frozen after its first paid run (guideline §7)."""
    path = cfg.path("prompt_locks")
    locks = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if version in locks and locks[version]["sha256"] != sha:
        raise SystemExit(f"prompt '{version}' changed after a paid run (locked {locks[version]['locked_at']}). "
                         f"Restore it, or copy it to a new version file and point the config at that version.")
    if write and version not in locks:
        locks[version] = {"sha256": sha, "locked_at": now_iso()}
        write_json(path, locks)


def render(tpl, cfg, dialect, seed, anchors, retrieved):
    system, user, _ = tpl
    d = cfg["dialects"][dialect]
    pairs = list(anchors) + list(retrieved)
    if pairs:
        examples = "\n".join(f"{i}. Standard: {p['standard']}\n   {d['name']}: {p['dialect_text']}"
                             for i, p in enumerate(pairs, 1))
    else:
        examples = NO_EXAMPLES
    c = seed["context"]
    gender = {"M": "man", "F": "woman"}.get(c["gender"], c["gender"] or "unspecified")
    speaker = f"{gender}, age {c['age_band']}, {c['location']}" + (f", substance: {c['substance']}" if c.get("substance") else "")
    vals = {"dialect_name": d["name"], "region": d["region"], "examples": examples, "speaker": speaker,
            "setting": (c["setting"] or "").replace("_", " "), "seed_text": seed["text"],
            "n_cues": len(seed["cue_spans"]), "cue_spans": "\n".join(f"{i}. {s}" for i, s in enumerate(seed["cue_spans"], 1))}
    return [{"role": "system", "content": Template(system).substitute(vals)},
            {"role": "user", "content": Template(user).substitute(vals)}]


# ---------------------------------------------------------------- item selection
def pilot_ids(cfg, seeds):
    """9 whole triplets (tiers balanced by design), balanced on condition and cue type. Saved once."""
    path = cfg.path("seeds_jsonl").parent / "pilot_ids.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["scenario_ids"]
    trip = defaultdict(list)
    for s in seeds:
        trip[s["triplet_id"]].append(s)
    tids = sorted(t for t, ss in trip.items() if len(ss) == 3)
    cond_of = {t: next(s["labels"]["condition"] for s in trip[t] if s["labels"]["risk_tier"] == "high") for t in tids}
    conds = sorted(set(cond_of.values()))
    rng, n = random.Random(cfg["random_seed"]), cfg["pilot"]["n_triplets"]
    best = None
    for _ in range(5000):
        pick = sorted(rng.sample(tids, n))
        cc = Counter(cond_of[t] for t in pick)
        cue = Counter(s["labels"]["cue_type"] for t in pick for s in trip[t])
        score = (max(cc.get(c, 0) for c in conds) - min(cc.get(c, 0) for c in conds),
                 abs(cue["explicit"] - cue["hinted"]))
        if best is None or score < best[0]:
            best = (score, pick)
    ids = sorted(s["scenario_id"] for t in best[1] for s in trip[t])
    write_json(path, {"created": now_iso(), "random_seed": cfg["random_seed"], "triplets": best[1],
                      "scenario_ids": ids, "condition_counts": dict(Counter(cond_of[t] for t in best[1]))})
    return ids


def select(cfg, stage, seeds, dialects_arg):
    by_id = {s["scenario_id"]: s for s in seeds}
    if stage == "smoke":
        ids, dialects = cfg["smoke"]["scenario_ids"], cfg["smoke"]["dialects"]
    elif stage == "poc":  # every seed, seed-major order: a budget stop leaves whole seeds, not whole dialects
        dialects = [d for d in (dialects_arg.split(",") if dialects_arg else cfg["poc"]["dialects"]) if d]
        return [(by_id[s["scenario_id"]], d) for s in seeds for d in dialects]
    elif stage == "pilot":
        ids, dialects = pilot_ids(cfg, seeds), cfg["pilot_dialects"]
    else:
        drop = set(cfg["seeds"]["drop_ids"])
        ids = [s["scenario_id"] for s in seeds if s["scenario_id"] not in drop]
        dialects = cfg["final_dialects"]
        problems = []
        if len(ids) != cfg["seeds"]["expected_count"]:
            problems.append(f"{len(ids)} seeds after drop_ids, expected {cfg['seeds']['expected_count']}")
        pend = [s["scenario_id"] for s in seeds if s["clinician_status"] == "pending" or s["native_edit_status"] == "pending"]
        if pend:
            problems.append(f"{len(pend)} seeds still pending clinician review / native editing")
        if problems:
            raise SystemExit("Full run blocked (guideline §4.5): " + "; ".join(problems))
    if dialects_arg:
        dialects = [d for d in dialects_arg.split(",") if d]
    unknown = [i for i in ids if i not in by_id] + [d for d in dialects if d not in cfg["dialects"]]
    if unknown:
        raise SystemExit(f"unknown scenario ids / dialects: {unknown}")
    return [(by_id[i], d) for d in dialects for i in ids]


# ---------------------------------------------------------------- one item
def parse_output(content):
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    obj = json.loads(text)
    jsonschema.validate(obj, SCHEMA)
    return obj


def classify(res):
    """-> (status, parsed or None, detail)"""
    if res.blocked:
        return "blocked", None, res.error or f"finish={res.finish_reason}/{res.native_finish_reason}"
    if res.error:
        return "api_error", None, res.error
    if res.finish_reason == "length":
        return "truncated", None, "finish_reason=length (raise api.max_tokens?)"
    if not res.content.strip():
        return "empty", None, f"finish={res.finish_reason}/{res.native_finish_reason}"
    try:
        obj = parse_output(res.content)
    except json.JSONDecodeError as e:
        return "invalid_json", None, str(e)
    except jsonschema.ValidationError as e:
        return "schema_error", None, e.message
    if not obj["text_bn_dialect"].strip():
        return "empty", None, "text_bn_dialect is empty"
    return "ok", obj, ""


def gen_meta(cfg, res):
    u = res.usage or {}
    a = cfg["api"]
    return {"model": a["model"], "model_served": res.model_served, "provider_served": res.provider_served,
            "reasoning_effort": a["reasoning_effort"], "temperature": a["temperature"],
            "max_tokens": a["max_tokens"], "seed": a["seed"],
            "finish_reason": res.finish_reason, "native_finish_reason": res.native_finish_reason,
            "blocked": res.blocked, "input_tokens": u.get("prompt_tokens"),
            "output_tokens": u.get("completion_tokens"),
            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "cost_usd": res.cost_usd, "cost_source": res.cost_source, "latency_s": res.latency_s,
            "attempts": res.attempts, "http_status": res.status_code, "generation_id": res.generation_id,
            "raw_path": res.raw_path, "timestamp": now_iso()}


# ---------------------------------------------------------------- run
def run(cfg, stage, dry_run=False, confirm=False, limit=None, dialects_arg=None, transport=None, sleep=None):
    """transport/sleep: test hooks (fake API, no waiting). Leave None for real runs."""
    seeds = load_seeds(cfg)
    version = cfg["draft"]["prompt_version"]
    tpl = load_template(cfg, version)
    check_lock(cfg, version, tpl[2])
    items = select(cfg, stage, seeds, dialects_arg)
    out_dir = cfg.path("drafts_dir") / stage / version
    drafts_path, fail_path = out_dir / "drafts.jsonl", out_dir / "failures.jsonl"

    # resume
    prev = read_jsonl(drafts_path)
    seed_sha = {s["scenario_id"]: s["text_sha"] for s in seeds}
    done = {(r["scenario_id"], r["dialect"]) for r in prev
            if r["seed_text_sha"] == seed_sha.get(r["scenario_id"]) and r["prompt_sha"] == tpl[2]}
    stale = {(r["scenario_id"], r["dialect"]) for r in prev if r["seed_text_sha"] != seed_sha.get(r["scenario_id"])}
    failed_before = {(r["scenario_id"], r["dialect"]) for r in read_jsonl(fail_path)}
    todo = [(s, d) for s, d in items if (s["scenario_id"], d) not in done]
    if not cfg["draft"]["retry_failed"]:
        todo = [(s, d) for s, d in todo if (s["scenario_id"], d) not in failed_before]
    if limit:
        todo = todo[:limit]

    needed = sorted({d for _, d in items})
    if stage == "poc":
        fewshot = {d: VashantorFewShot(cfg, d) for d in needed}
    else:
        fewshot = {d: FewShot(cfg, d, allow_none=(stage == "smoke")) for d in needed}
    rendered = [(s, d, *fewshot[d].for_seed(s["text"])) for s, d in todo]
    msgs = [render(tpl, cfg, d, s, an, rt) for s, d, an, rt in rendered]

    # pre-flight estimate
    p_in = cfg["pricing_usd_per_million"]["input"] / 1e6
    p_out = cfg["pricing_usd_per_million"]["output"] / 1e6
    est_prompt = [sum(estimate_tokens(m["content"]) for m in mm) for mm in msgs]
    exp_cost = sum(t * p_in + cfg["estimate"]["output_tokens_per_call"] * p_out for t in est_prompt)
    worst = sum(t * p_in + cfg["api"]["max_tokens"] * p_out for t in est_prompt)
    a = cfg["api"]
    print(f"== draft | stage={stage} | prompt={version} ({tpl[2][:10]}) | model={a['model']} "
          f"| effort={a['reasoning_effort']} | temp={a['temperature']}")
    print(f"   items {len(items)} | done {len(done & {(s['scenario_id'], d) for s, d in items})} "
          f"| stale {len(stale)} | previously failed {len(failed_before)} | to run now {len(todo)}")
    print("   few-shot: " + ", ".join(f"{d}={fs.mode}" for d, fs in fewshot.items()))
    if any(fs.mode == "none" for fs in fewshot.values()):
        print("   NOTE: zero-shot (no corpora/anchors yet). Smoke output tests the plumbing only; it is not data.")
    if todo:
        print(f"   est. prompt tokens/call ~{sum(est_prompt) // len(est_prompt)} | "
              f"expected cost ~${exp_cost:.4f} | worst case ${worst:.4f}")

    if dry_run:
        pdir = out_dir / "dryrun_prompts"
        pdir.mkdir(parents=True, exist_ok=True)
        for (s, d, _, _), mm in list(zip(rendered, msgs))[:5]:
            (pdir / f"{s['scenario_id']}_{d}.txt").write_text(
                "\n\n".join(f"### {m['role'].upper()}\n{m['content']}" for m in mm), encoding="utf-8")
        print(f"   dry run: no API calls. Sample prompts -> {pdir}")
        return
    if not todo:
        print("   nothing to do.")
        return
    if stage != "smoke" and not confirm:
        raise SystemExit("   Paid stage: re-run with --confirm-spend after the owner approves the estimate above.")

    ledger = Ledger(cfg.path("ledger"), stage, cfg["budget"].get(f"{stage}_usd"), cfg["budget"]["total_usd"])
    print(f"   budget: {ledger.status()} | remaining ${ledger.remaining():.4f}")
    if worst > ledger.remaining():
        print("   NOTE: worst case exceeds the remaining budget; the run stops when the next call no longer fits.")
    extra = {"transport": transport} if transport else {}
    if sleep:
        extra["sleep"] = sleep
    client = OpenRouterClient(cfg, ledger, cfg.path("raw_dir") / stage, **extra)
    check_lock(cfg, version, tpl[2], write=True)

    stop = threading.Event()
    stop_reason = [None]
    lock = threading.Lock()
    counts = Counter()
    started = now_iso()

    def work(job):
        idx, (s, d, anchors, retrieved), messages = job
        if stop.is_set():
            return
        sid = s["scenario_id"]
        try:
            res = client.chat(messages, schema=SCHEMA, schema_name="dialect_draft", tag=f"{stage}:{sid}:{d}")
        except (BudgetExceeded, FatalAPIError) as e:
            with lock:
                if not stop.is_set():
                    stop_reason[0] = f"{type(e).__name__}: {e}"
                    print(f"   STOP: {stop_reason[0]}")
                stop.set()
            return
        status, obj, detail = classify(res)
        row = {"scenario_id": sid, "dialect": d, "stage": stage, "prompt_version": version, "prompt_sha": tpl[2],
               "seed_text_sha": s["text_sha"], "status": status,
               "fewshot": {"mode": fewshot[d].mode, "k": len(retrieved), "anchor_ids": [x["pair_id"] for x in anchors],
                           "retrieved": [[x["pair_id"], x["score"]] for x in retrieved]},
               "gen": gen_meta(cfg, res)}
        if status == "ok":
            row.update(obj)
        else:
            row.update({"error": detail, "content_head": res.content[:500]})
        with lock:
            append_jsonl(drafts_path if status == "ok" else fail_path, row)
            counts[status] += 1
            g = row["gen"]
            print(f"   [{sum(counts.values())}/{len(todo)}] {sid} {d:<11} {s['labels']['risk_tier']:<4} {status:<12} "
                  f"in={g['input_tokens']} out={g['output_tokens']} (reasoning {g['reasoning_tokens']}) "
                  f"${res.cost_usd:.5f} | {ledger.status()}" + (f" | {detail[:120]}" if detail else ""))

    with ThreadPoolExecutor(max_workers=max(1, int(a["concurrency"]))) as pool:
        list(pool.map(work, [(i, r, m) for i, (r, m) in enumerate(zip(rendered, msgs))]))

    not_attempted = len(todo) - sum(counts.values())
    summary = {"stage": stage, "started": started, "finished": now_iso(), "prompt_version": version,
               "prompt_sha": tpl[2], "counts": dict(counts), "not_attempted": not_attempted,
               "stop_reason": stop_reason[0], "cost_run_usd": round(ledger.spent_run, 6),
               "api": {k: v for k, v in a.items() if k != "key_env"}, "libs": lib_versions()}
    append_jsonl(out_dir / "runs.jsonl", summary)
    print(f"== done: {dict(counts)} | not attempted {not_attempted} | {ledger.status()}")
    if stop_reason[0]:
        print(f"   stopped early: {stop_reason[0]}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "poc", "pilot", "full"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--confirm-spend", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dialects")
    ap.add_argument("--config")
    x = ap.parse_args()
    run(load_config(x.config), x.stage, x.dry_run, x.confirm_spend, x.limit, x.dialects)


if __name__ == "__main__":
    main()
