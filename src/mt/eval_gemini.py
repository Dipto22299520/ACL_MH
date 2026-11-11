"""Gemini (via OpenRouter) on the Vashantor test set: retrieved few-shot translation.

    python -m src.mt.eval_gemini --direction std2dia --limit 10 --confirm-spend   # calibrate
    python -m src.mt.eval_gemini --direction std2dia --confirm-spend              # full test set

Each test sentence gets the k most similar train pairs (char TF-IDF on the source side)
as examples. Spend goes through the same ledger as the drafting pipeline, under
budget.vashantor_usd and budget.total_usd. Resumable: finished sentences are skipped.
Failed calls are logged and scored as empty output (never dropped).
"""
import argparse
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from string import Template

import jsonschema

from ..common import Config, append_jsonl, lib_versions, load_config, now_iso, read_jsonl, sha256_text, write_json
from ..draft import check_lock
from ..llm import BudgetExceeded, FatalAPIError, Ledger, OpenRouterClient, estimate_tokens
from ..retrieve import Retriever
from .data import DIRECTIONS, file_hashes, load_split, sides
from .metrics import score
from .textnorm import NORMALIZER

SCHEMA = {"type": "object", "properties": {"translation": {"type": "string"}},
          "required": ["translation"], "additionalProperties": False}
STYLE = {
    "std2dia": "Write it the way a native speaker from $region talks: use $dialect_name grammar, verb endings, "
               "pronouns and vocabulary, as in the examples, not Standard Bangla with a few dialect words.",
    "dia2std": "Write natural Standard Bangla (cholito bhasha), as in the examples.",
}


def load_template(cfg, version):
    raw = (cfg.path("prompts_dir") / f"{version}.txt").read_text(encoding="utf-8")
    body = raw[raw.index("=== SYSTEM ==="):]
    sys_part, user_part = body.split("=== USER ===")
    return sys_part.replace("=== SYSTEM ===", "", 1).strip(), user_part.strip(), sha256_text(raw)


def render(tpl, cfg, dialect, direction, source, examples):
    d = cfg["dialects"][dialect]
    names = {"standard": "Standard Bangla", "dialect_text": d["name"]}
    src, tgt = sides(direction)
    base = {"dialect_name": d["name"], "region": d["region"]}
    vals = dict(base, src_name=names[src], tgt_name=names[tgt], source=source,
                style=Template(STYLE[direction]).substitute(base),
                examples="\n".join(f"{i}. {names[src]}: {p[src]}\n   {names[tgt]}: {p[tgt]}"
                                   for i, p in enumerate(examples, 1)) or "(none)")
    return [{"role": "system", "content": Template(tpl[0]).substitute(vals)},
            {"role": "user", "content": Template(tpl[1]).substitute(vals)}]


def system_name(cfg, k):
    return f"{cfg['api']['model'].split('/')[-1]}_k{k}"


def run(cfg, direction, dialect="chittagong", k=None, limit=None, confirm=False, transport=None):
    k = cfg["mt"]["k"] if k is None else k
    version = cfg["mt"]["prompt_version"]
    tpl = load_template(cfg, version)
    check_lock(cfg, version, tpl[2])
    src, tgt = sides(direction)
    train, test = load_split(cfg, dialect, "train"), load_split(cfg, dialect, "test")
    retr = Retriever(train, cfg["retrieval"]["ngram_range"], key=src) if k else None
    sysname = system_name(cfg, k)
    name = f"{sysname}_{dialect}_{direction}"
    preds_dir = cfg.path("drafts_dir").parent / "mt" / "preds"
    preds_path, fail_path = preds_dir / f"{name}.jsonl", preds_dir / f"{name}.failures.jsonl"
    done = {r["idx"] for r in read_jsonl(preds_path)}
    todo = [r for r in test if r["idx"] not in done]
    if limit:
        todo = todo[:limit]
    jobs = []
    for r in todo:
        ex = retr.top_k(r[src], k) if retr else []
        jobs.append((r, ex, render(tpl, cfg, dialect, direction, r[src], ex)))

    mt_cfg = Config({**cfg, "api": {**cfg["api"], "max_tokens": cfg["mt"]["max_tokens"]}}, cfg.root)
    a = mt_cfg["api"]
    p_in, p_out = cfg["pricing_usd_per_million"]["input"] / 1e6, cfg["pricing_usd_per_million"]["output"] / 1e6
    est = [sum(estimate_tokens(m["content"]) for m in j[2]) for j in jobs]
    print(f"== gemini MT | {name} | prompt {version} ({tpl[2][:10]}) | effort {a['reasoning_effort']} | temp {a['temperature']}")
    print(f"   test {len(test)} | done {len(done)} | to run {len(todo)} | k={k}")
    if not todo:
        return finalize(cfg, name, sysname, direction, dialect, test, k, tpl, a)
    print(f"   est. prompt tokens/call ~{sum(est) // len(est)} | worst case ${sum(t * p_in + a['max_tokens'] * p_out for t in est):.4f}")
    if not confirm:
        raise SystemExit("   Paid run: add --confirm-spend.")
    ledger = Ledger(cfg.path("ledger"), "vashantor", cfg["budget"].get("vashantor_usd"), cfg["budget"]["total_usd"])
    print(f"   budget: {ledger.status()}")
    client = OpenRouterClient(mt_cfg, ledger, cfg.path("raw_dir") / "vashantor", **({"transport": transport} if transport else {}))
    check_lock(cfg, version, tpl[2], write=True)
    stop, lock, counts = threading.Event(), threading.Lock(), Counter()

    def work(job):
        r, ex, msgs = job
        if stop.is_set():
            return
        try:
            res = client.chat(msgs, schema=SCHEMA, schema_name="translation", tag=f"vashantor:{name}:{r['idx']}")
        except (BudgetExceeded, FatalAPIError) as e:
            with lock:
                if not stop.is_set():
                    print(f"   STOP: {type(e).__name__}: {e}")
                stop.set()
            return
        status, hyp, err = "ok", None, ""
        if res.blocked:
            status, err = "blocked", res.error or f"{res.finish_reason}/{res.native_finish_reason}"
        elif res.error:
            status, err = "api_error", res.error
        elif res.finish_reason == "length":
            status, err = "truncated", "finish_reason=length"
        else:
            try:
                obj = json.loads(res.content.strip().removeprefix("```json").removesuffix("```"))
                jsonschema.validate(obj, SCHEMA)
                hyp = " ".join(obj["translation"].split())
                if not hyp:
                    status, err = "empty", "empty translation"
            except (json.JSONDecodeError, jsonschema.ValidationError) as e:
                status, err = "invalid_json", str(e)[:200]
        u = res.usage or {}
        row = {"idx": r["idx"], "src": r[src], "ref": r[tgt], "hyp": hyp or "", "system": sysname,
               "direction": direction, "status": status, "examples": [p["pair_id"] for p in ex],
               "gen": {"model_served": res.model_served, "provider": res.provider_served,
                       "finish_reason": res.finish_reason, "native_finish_reason": res.native_finish_reason,
                       "input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"),
                       "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                       "cost_usd": res.cost_usd, "latency_s": res.latency_s, "attempts": res.attempts,
                       "raw_path": res.raw_path}}
        with lock:
            append_jsonl(preds_path if status == "ok" else fail_path, dict(row, error=err) if err else row)
            counts[status] += 1
            n = sum(counts.values())
            if n % 25 == 0 or n == len(jobs) or status != "ok":
                print(f"   [{n}/{len(jobs)}] {dict(counts)} | {ledger.status()}" + (f" | {r['idx']}: {status} {err[:100]}" if err else ""))

    with ThreadPoolExecutor(max_workers=cfg["mt"]["concurrency"]) as pool:
        list(pool.map(work, jobs))
    print(f"== done {dict(counts)} | {ledger.status()}")
    return finalize(cfg, name, sysname, direction, dialect, test, k, tpl, a)


def finalize(cfg, name, sysname, direction, dialect, test, k, tpl, api):
    preds_dir = cfg.path("drafts_dir").parent / "mt" / "preds"
    ok = {r["idx"]: r for r in read_jsonl(preds_dir / f"{name}.jsonl")}
    fails = read_jsonl(preds_dir / f"{name}.failures.jsonl")
    if len(ok) < len(test):
        print(f"   {len(ok)}/{len(test)} finished; metrics are written when every test sentence has an answer.")
        return None
    src, tgt = sides(direction)
    hyps = [ok[r["idx"]]["hyp"] for r in test]
    calls = list(ok.values()) + fails
    g = lambda key: [c["gen"][key] for c in calls if isinstance(c["gen"].get(key), (int, float))]
    meta = {"system": sysname, "kind": "api few-shot (retrieved)", "dialect": dialect, "direction": direction,
            "created": now_iso(), "test": score(hyps, [r[tgt] for r in test]), "k": k,
            "prompt_version": cfg["mt"]["prompt_version"], "prompt_sha": tpl[2],
            "api": {kk: v for kk, v in api.items() if kk != "key_env"}, "normalizer": NORMALIZER,
            "calls": len(calls), "failures": dict(Counter(f["status"] for f in fails)),
            "cost_usd": round(sum(g("cost_usd")), 5),
            "mean_tokens": {key: round(sum(g(key)) / max(1, len(g(key))), 1)
                            for key in ("input_tokens", "output_tokens", "reasoning_tokens")},
            "mean_latency_s": round(sum(g("latency_s")) / max(1, len(g("latency_s"))), 2),
            "data_sha256": file_hashes(cfg, dialect), "libs": lib_versions()}
    write_json(preds_dir / f"{name}.meta.json", meta)
    print(f"   TEST: {meta['test']} | cost ${meta['cost_usd']}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", required=True, choices=DIRECTIONS)
    ap.add_argument("--dialect", default="chittagong")
    ap.add_argument("--k", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--confirm-spend", action="store_true")
    ap.add_argument("--config")
    a = ap.parse_args()
    run(load_config(a.config), a.direction, a.dialect, a.k, a.limit, a.confirm_spend)


if __name__ == "__main__":
    main()
