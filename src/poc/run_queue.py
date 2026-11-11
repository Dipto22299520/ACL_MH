"""Run the M proof of concept over every model in the pool, smallest first, then rebuild the report.

    python -m src.poc.run_queue                                   # zero-shot + M (Standard-trained)
    python -m src.poc.run_queue --systems dlora --first priority  # M-dia (mental health in dialect text), informative models first

A model starts only when it is ready: its download log says OK (or, for a locally built model, its
folder has weights). Models still downloading are retried after the others; a failed download is
retried up to the time limit. Each model runs in its own process (clean GPU memory) and is resumable:
finished parts are skipped, so the queue can be stopped and restarted at any time.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = Path(r"D:\models")
LOGS = ROOT / "data" / "poc" / "logs"
T5 = {"POC_PYLIBS": ".pylibs5"}  # transformers 5.x (Qwen3.5)
# (repo or local folder name, extra env)
POOL = [
    ("Qwen/Qwen3-0.6B", {}),
    ("google/gemma-3-1b-it", {}),
    ("md-nishat-008/TigerLLM-1B-it", {}),
    ("Qwen/Qwen3.5-0.8B", T5),
    ("meta-llama/Llama-3.2-1B-Instruct", {}),
    ("hishab/titulm-llama-3.2-1b-v2.0-Instruct-v1.0", {}),
    ("local:BanglaLLM__BanglaLLama-3.2-1b-instruct-merged", {}),
    ("Qwen/Qwen3-1.7B", {}),
    ("Qwen/Qwen3.5-2B", T5),
    ("sarvamai/sarvam-1", {}),
    ("google/gemma-2-2b-it", {}),
    ("Qwen/Qwen2.5-3B-Instruct", {}),
    ("meta-llama/Llama-3.2-3B-Instruct", {}),
    ("hishab/titulm-llama-3.2-3b-v2.0-Instruct-v1.0", {}),
]
# first for D / M+D: smallest and largest M gaps, and the fastest model
PRIORITY = ["hishab/titulm-llama-3.2-1b-v2.0-Instruct-v1.0", "google/gemma-2-2b-it", "Qwen/Qwen3.5-0.8B",
            "sarvamai/sarvam-1", "meta-llama/Llama-3.2-3B-Instruct"]


def downloaded():
    ok = set()
    for f in LOGS.glob("download_*.log"):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"^OK\s+(\S+)", line)
            if m:
                ok.add(m.group(1))
    return ok


def folder(entry):
    return MODELS / (entry[6:] if entry.startswith("local:") else entry.replace("/", "__"))


def ready(entry, ok):
    if entry.startswith("local:"):
        return any(folder(entry).glob("*.safetensors"))
    return entry in ok


def finished(out, systems):
    for s in systems:
        if s in ("zeroshot", "vlora"):
            if not (out / f"preds_{s}.jsonl").exists():
                return False
        elif not all((out / f"preds_{o}_f{k}.jsonl").exists() for o in ({"mtrans": ["mrerun", "mtrans"]}.get(s, [s]))
                     for k in range(5)):
            return False
    return True


def main(systems=("zeroshot", "mlora"), first=(), max_wait_s=6 * 3600):
    pending, t0 = list(POOL), time.time()
    pending.sort(key=lambda e: first.index(e[0]) if e[0] in first else len(first))
    while pending:
        ok = downloaded()
        nxt = next(((e, env) for e, env in pending if ready(e, ok)), None)
        if nxt is None:
            if time.time() - t0 > max_wait_s:
                for e, _ in pending:
                    print(f"SKIP {e}: not ready after {max_wait_s // 3600}h", flush=True)
                break
            time.sleep(60)
            continue
        entry, env = nxt
        name = folder(entry).name.split("__", 1)[-1]
        out = ROOT / "data" / "poc" / "mh" / name
        if finished(out, systems):
            print(f"HAVE {entry}: finished earlier, skipped", flush=True)
            pending.remove(nxt)
            continue
        log = LOGS / f"mh_{name}.log"
        print(f"RUN  {entry} -> {log.name}", flush=True)
        t = time.time()
        with open(log, "a", encoding="utf-8") as fh:
            code = subprocess.call([sys.executable, "-m", "src.poc.mh_cls", "--model", str(folder(entry)), "--name", name,
                                   "--systems", ",".join(systems)],
                                   cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                                   env={**os.environ, "PYTHONIOENCODING": "utf-8", **env})
        print(f"DONE {entry} exit={code} {time.time() - t:.0f}s", flush=True)
        pending.remove(nxt)
        subprocess.call([sys.executable, "-m", "src.poc.mh_report"], cwd=ROOT, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="zeroshot,mlora")
    ap.add_argument("--first", default="", help="'priority' or a comma list of repo names to run first")
    a = ap.parse_args()
    main(a.systems.split(","), PRIORITY if a.first == "priority" else [x for x in a.first.split(",") if x])
