"""OpenRouter chat client with retries, raw logging, and a spend ledger.

Money safety:
  * Before every call we reserve its worst-case cost (estimated prompt tokens at the
    input price + max_tokens at the output price). The call is refused if that would
    push spend past the stage cap or the total cap. Caps are cumulative: spend is
    read back from data/ledger.jsonl, which records every paid call.
  * 401 (bad key) and 402 (no credit) stop the whole run (FatalAPIError).
  * The API key is only ever placed in the Authorization header. It is never logged,
    saved, or printed.
"""
import json
import os
import random
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field

import requests

from .common import append_jsonl, now_iso, read_jsonl, write_json

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
FATAL_STATUS = {401, 402}
SAFETY_NATIVE = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY", "RECITATION"}


class BudgetExceeded(Exception):
    pass


class FatalAPIError(Exception):
    pass


def estimate_tokens(text):
    """Conservative token estimate: ~2 chars/token for Bangla, ~4 for everything else."""
    bn = sum(1 for ch in text if "ঀ" <= ch <= "৿")
    return int(bn / 2 + (len(text) - bn) / 4) + 8


# ---------------------------------------------------------------- ledger
class Ledger:
    def __init__(self, path, stage, stage_cap, total_cap):
        if stage_cap is None:
            raise BudgetExceeded(f"budget.{stage}_usd is null in config.yaml: stage '{stage}' may not spend. "
                                 "The owner must set it first.")
        self.path, self.stage = path, stage
        self.stage_cap, self.total_cap = float(stage_cap), float(total_cap)
        rows = read_jsonl(path)
        self.spent_total = sum(r["cost_usd"] for r in rows)
        self.spent_stage = sum(r["cost_usd"] for r in rows if r["stage"] == stage)
        self.spent_run = 0.0
        self._reserved = {}
        self._lock = threading.Lock()

    def remaining(self):
        held = sum(self._reserved.values())
        return min(self.stage_cap - self.spent_stage, self.total_cap - self.spent_total) - held

    def reserve(self, amount):
        with self._lock:
            if amount > self.remaining():
                raise BudgetExceeded(
                    f"next call needs up to ${amount:.4f} but only ${max(self.remaining(), 0):.4f} is left "
                    f"(stage '{self.stage}': ${self.spent_stage:.4f} of ${self.stage_cap:.2f}; "
                    f"total: ${self.spent_total:.4f} of ${self.total_cap:.2f})")
            token = uuid.uuid4().hex
            self._reserved[token] = amount
            return token

    def commit(self, token, cost, record):
        with self._lock:
            self._reserved.pop(token, None)
            self.spent_total += cost
            self.spent_stage += cost
            self.spent_run += cost
            append_jsonl(self.path, {"ts": now_iso(), "stage": self.stage, "cost_usd": cost, **record})

    def status(self):
        return (f"run ${self.spent_run:.4f} | stage '{self.stage}' ${self.spent_stage:.4f}/{self.stage_cap:.2f} "
                f"| total ${self.spent_total:.4f}/{self.total_cap:.2f}")


# ---------------------------------------------------------------- client
@dataclass
class CallResult:
    call_id: str
    status_code: int = 0
    content: str = ""
    reasoning: str = ""
    finish_reason: str = None
    native_finish_reason: str = None
    usage: dict = field(default_factory=dict)
    cost_usd: float = 0.0
    cost_source: str = "none"
    model_served: str = None
    provider_served: str = None
    generation_id: str = None
    latency_s: float = 0.0
    attempts: int = 0
    raw_path: str = None
    error: str = None

    @property
    def blocked(self):
        """True when the provider's safety system stopped the output."""
        if self.finish_reason == "content_filter":
            return True
        if (self.native_finish_reason or "").upper() in SAFETY_NATIVE:
            return True
        err = (self.error or "").lower()
        return any(w in err for w in ("safety", "blocked", "moderation", "prohibited", "content_filter"))


def _requests_transport(url, headers, body, timeout):
    r = requests.post(url, headers=headers, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                      timeout=timeout)
    try:
        payload = r.json()
    except ValueError:
        payload = {"_non_json_body": r.text[:2000]}
    return r.status_code, dict(r.headers), payload


class OpenRouterClient:
    def __init__(self, cfg, ledger, raw_dir, transport=None, sleep=time.sleep):
        api = cfg["api"]
        self.api, self.cfg = api, cfg
        self.ledger, self.raw_dir = ledger, raw_dir
        self.transport = transport or _requests_transport
        self.sleep = sleep
        self.price_in = cfg["pricing_usd_per_million"]["input"] / 1e6
        self.price_out = cfg["pricing_usd_per_million"]["output"] / 1e6
        self._key = os.environ.get(api["key_env"], "").strip()
        if not self._key and transport is None:
            raise FatalAPIError(f"{api['key_env']} is not set (env var or .env file in the project folder).")

    # --- request body
    def build_body(self, messages, schema=None, schema_name="output"):
        a = self.api
        body = {
            "model": a["model"],
            "messages": messages,
            "temperature": a["temperature"],
            "max_tokens": a["max_tokens"],
            "seed": a["seed"],
            "reasoning": {"effort": a["reasoning_effort"]},
            "usage": {"include": True},
        }
        if a.get("provider_prefs"):
            body["provider"] = dict(a["provider_prefs"])
        if a.get("safety_settings"):
            body["safety_settings"] = a["safety_settings"]
        if schema is not None and a.get("structured_output", True):
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": schema_name, "strict": True, "schema": schema}}
        return body

    def worst_case_cost(self, messages):
        prompt = sum(estimate_tokens(m["content"]) for m in messages)
        return prompt * self.price_in + self.api["max_tokens"] * self.price_out

    def cost_from_usage(self, usage):
        if isinstance(usage.get("cost"), (int, float)):
            return float(usage["cost"]), "usage.cost"
        pin = usage.get("prompt_tokens") or 0
        pout = usage.get("completion_tokens") or 0  # includes reasoning tokens on OpenRouter
        if pin or pout:
            return pin * self.price_in + pout * self.price_out, "tokens_x_config_price"
        return 0.0, "none"

    # --- call
    def chat(self, messages, schema=None, schema_name="output", tag=""):
        res = CallResult(call_id=f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}")
        body = self.build_body(messages, schema, schema_name)
        token = self.ledger.reserve(self.worst_case_cost(messages))  # may raise BudgetExceeded
        url = self.api["base_url"].rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                   "X-Title": "dialect-mh research pipeline"}
        r = self.api["retries"]
        log_attempts, payload, status = [], None, 0
        t0 = time.time()
        try:
            for attempt in range(1, r["max_attempts"] + 1):
                res.attempts = attempt
                ta = time.time()
                try:
                    status, resp_headers, payload = self.transport(url, headers, body, self.api["timeout_s"])
                except requests.RequestException as e:
                    status, resp_headers, payload = 0, {}, {"_transport_error": f"{type(e).__name__}: {e}"}
                err = payload.get("error") if isinstance(payload, dict) else None
                err_code = err.get("code") if isinstance(err, dict) else None
                log_attempts.append({"attempt": attempt, "status": status, "latency_s": round(time.time() - ta, 3),
                                     "error": err if err else payload.get("_transport_error")})
                if status in FATAL_STATUS or err_code in FATAL_STATUS:
                    raise FatalAPIError(f"HTTP {status or err_code}: {err or payload} "
                                        "(401 = bad key, 402 = out of credit). Stopping the run.")
                retryable = status == 0 or status in RETRY_STATUS or (status == 200 and err_code in RETRY_STATUS)
                if not retryable or attempt == r["max_attempts"]:
                    break
                delay = min(r["max_delay_s"], r["base_delay_s"] * 2 ** (attempt - 1)) * (0.5 + random.random())
                retry_after = (resp_headers or {}).get("Retry-After") or (resp_headers or {}).get("retry-after")
                if retry_after:
                    try:
                        delay = max(delay, float(retry_after))
                    except ValueError:
                        pass
                self.sleep(delay)
        finally:
            res.latency_s = round(time.time() - t0, 3)
            res.status_code = status
            if isinstance(payload, dict):
                self._parse(payload, res)
            res.cost_usd, res.cost_source = self.cost_from_usage(res.usage)
            res.raw_path = self._save_raw(res, tag, body, log_attempts, payload)
            self.ledger.commit(token, res.cost_usd, {
                "call_id": res.call_id, "tag": tag, "model": self.api["model"], "cost_source": res.cost_source,
                "prompt_tokens": res.usage.get("prompt_tokens"), "completion_tokens": res.usage.get("completion_tokens"),
                "status": status, "generation_id": res.generation_id})
        return res

    @staticmethod
    def _parse(payload, res):
        err = payload.get("error")
        if err:
            res.error = json.dumps(err, ensure_ascii=False) if not isinstance(err, str) else err
        elif "_transport_error" in payload:
            res.error = payload["_transport_error"]
        elif "_non_json_body" in payload:
            res.error = "non-JSON response: " + payload["_non_json_body"][:300]
        res.usage = payload.get("usage") or {}
        res.generation_id = payload.get("id")
        res.model_served = payload.get("model")
        res.provider_served = payload.get("provider")
        choices = payload.get("choices") or []
        if choices:
            ch = choices[0]
            msg = ch.get("message") or {}
            res.content = msg.get("content") or ""
            res.reasoning = msg.get("reasoning") or ""
            res.finish_reason = ch.get("finish_reason")
            res.native_finish_reason = ch.get("native_finish_reason")
            if ch.get("error") and not res.error:
                res.error = json.dumps(ch["error"], ensure_ascii=False)

    def _save_raw(self, res, tag, body, attempts, payload):
        path = self.raw_dir / f"{res.call_id}.json"
        write_json(path, {"call_id": res.call_id, "tag": tag, "ts": now_iso(), "request": body,
                          "attempts": attempts, "response": payload,
                          "summary": {k: v for k, v in asdict(res).items() if k not in ("content", "reasoning")}})
        return str(path)
