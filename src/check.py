"""Free pre-flight checks. Makes NO paid calls.

    python -m src.check

* model exists on OpenRouter; live price == config price; reasoning effort supported
* API key works (GET /key: credit limit, remaining, usage); the key itself is never printed
* seeds load; ledger spend so far vs caps
"""
import argparse
import os

import requests

from .common import load_config, read_jsonl
from .seeds import load_seeds


def run(cfg):
    a, ok = cfg["api"], True
    base = a["base_url"].rstrip("/")
    print(f"== check | provider={a['provider']} | model={a['model']}")

    # model + price (public endpoint, no key)
    try:
        models = requests.get(f"{base}/models", timeout=30).json()["data"]
        m = next((x for x in models if x["id"] == a["model"]), None)
    except Exception as e:
        m, ok = None, False
        print(f"   [FAIL] could not read model list: {e}")
    if m:
        live_in = float(m["pricing"]["prompt"]) * 1e6
        live_out = float(m["pricing"]["completion"]) * 1e6
        cfg_p = cfg["pricing_usd_per_million"]
        same = abs(live_in - cfg_p["input"]) < 1e-9 and abs(live_out - cfg_p["output"]) < 1e-9
        ok &= same
        print(f"   [{'ok' if same else 'FAIL'}] price live ${live_in:g}/${live_out:g} per M in/out; "
              f"config ${cfg_p['input']:g}/${cfg_p['output']:g}")
        efforts = (m.get("reasoning") or {}).get("supported_efforts") or []
        eff_ok = a["reasoning_effort"] in efforts
        ok &= eff_ok
        print(f"   [{'ok' if eff_ok else 'FAIL'}] reasoning effort '{a['reasoning_effort']}' in {efforts}")
        need = {"response_format", "seed", "reasoning", "temperature", "max_tokens"}
        missing = need - set(m.get("supported_parameters") or [])
        ok &= not missing
        print(f"   [{'ok' if not missing else 'FAIL'}] supported params" + (f" missing: {missing}" if missing else ""))
    elif m is None and ok:
        ok = False
        print(f"   [FAIL] model {a['model']} not found on OpenRouter")

    # key (free endpoint)
    key = os.environ.get(a["key_env"], "").strip()
    if not key:
        ok = False
        print(f"   [FAIL] {a['key_env']} not set (env var, or a .env file next to config.yaml)")
    else:
        try:
            r = requests.get(f"{base}/key", headers={"Authorization": f"Bearer {key}"}, timeout=30)
            if r.status_code == 200:
                d = r.json().get("data", {})
                print(f"   [ok] key accepted | credit limit: {d.get('limit')} | remaining: {d.get('limit_remaining')} "
                      f"| used so far: {d.get('usage')} | free tier: {d.get('is_free_tier')}")
            else:
                ok = False
                print(f"   [FAIL] key check HTTP {r.status_code}: {r.text[:200]}")
        except Exception as e:
            ok = False
            print(f"   [FAIL] key check error: {type(e).__name__}")

    seeds = load_seeds(cfg)
    print(f"   [ok] seeds: {len(seeds)} rows")
    rows = read_jsonl(cfg.path("ledger"))
    b = cfg["budget"]
    for st in ("smoke", "pilot", "full"):
        spent = sum(r["cost_usd"] for r in rows if r["stage"] == st)
        cap = b.get(f"{st}_usd")
        print(f"   budget {st:<5}: spent ${spent:.4f} / cap {('$%.2f' % cap) if cap is not None else 'NOT SET (no spending)'}")
    print(f"   budget total: spent ${sum(r['cost_usd'] for r in rows):.4f} / cap ${b['total_usd']:.2f}")
    print("== check " + ("passed" if ok else "FAILED"))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    raise SystemExit(0 if run(load_config(ap.parse_args().config)) else 1)


if __name__ == "__main__":
    main()
