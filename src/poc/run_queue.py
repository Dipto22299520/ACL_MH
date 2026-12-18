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
sys.path.insert(0, str(ROOT))
from src.common import adapters_dir, models_dir  # noqa: E402
from src.progress import bar, child_env, say  # noqa: E402

MODELS = models_dir()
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
SCALE = [("Qwen/Qwen3-8B", {})]  # --pool scale (download wave 4)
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
    """Download log says OK, or the folder already has a config and weights (copied in, or downloaded earlier)."""
    f = folder(entry)
    has = (f / "config.json").exists() and (any(f.glob("*.safetensors")) or any(f.glob("*.bin")))
    return has if entry.startswith("local:") else entry in ok or has


def finished(out, systems, extra_tags=()):
    for s in systems:
        if s in ("zeroshot", "vlora"):
            if not (out / f"preds_{s}.jsonl").exists():
                return False
            continue
        outs = {"mtrans": ["mrerun", "mtrans"]}.get(s, [s])
        if not all((out / f"preds_{o}_f{k}.jsonl").exists() for o in outs for k in range(5)):
            return False
        if s != "mtrans" and not all((out / "extra" / f"{t}_{s}_f{k}.jsonl").exists()
                                     for t in extra_tags for k in range(5)):
            return False
    return True


def main(systems=("zeroshot", "mlora"), first=(), max_wait_s=6 * 3600, pool=None, extra=None, only=None,
         train_seed=None, out_root=None, save_adapters=False, rescore=False):
    """extra: comma list of extra item files scored with every fold's adapter (not for mtrans, which runs without)."""
    pending, t0 = list(pool or POOL), time.time()
    if only:
        pending = [e for e in pending if e[0] in only or folder(e[0]).name.split("__", 1)[-1] in only]
    extra_tags = [Path(x).parent.name for x in extra.split(",")] if extra else []
    mh_root = Path(out_root) if out_root else ROOT / "data" / "poc" / "mh"
    pending.sort(key=lambda e: first.index(e[0]) if e[0] in first else len(first))
    models_bar = bar(total=len(pending), desc=f"models [{','.join(systems)}]", unit="model")
    while pending:
        ok = downloaded()
        nxt = next(((e, env) for e, env in pending if ready(e, ok)), None)
        if nxt is None:
            if time.time() - t0 > max_wait_s:
                for e, _ in pending:
                    say(f"SKIP {e}: not ready after {max_wait_s // 3600}h")
                break
            models_bar.set_postfix_str("waiting for downloads")
            time.sleep(60)
            continue
        entry, env = nxt
        name = folder(entry).name.split("__", 1)[-1]
        out = mh_root / name
        if not rescore and finished(out, systems, extra_tags):
            say(f"HAVE {entry}: finished earlier, skipped")
            pending.remove(nxt)
            models_bar.update(1)
            continue
        log = LOGS / (f"mh_{name}.log" if not out_root else f"mh_{name}_{Path(out_root).name}.log")
        LOGS.mkdir(parents=True, exist_ok=True)
        say(f"RUN  {entry} -> {log.name}")
        models_bar.set_postfix_str(name)
        t = time.time()
        common = ["--model", str(folder(entry)), "--name", name]
        common += ["--train-seed", str(train_seed)] if train_seed is not None else []
        common += ["--out-root", str(out_root)] if out_root else []
        # replicates train their own D / control adapters: never overwrite the main run's adapters
        common += ["--adapter-dir", str(adapters_dir() / f"replicate_{Path(out_root).name}")] if out_root else []
        calls = []  # mtrans cannot score extra sets, so it runs in its own call without them
        rest = [s for s in systems if s != "mtrans" and not (rescore and s in ("zeroshot", "vlora"))]
        flags = (["--save-adapters"] if save_adapters else []) + (["--rescore"] if rescore else [])
        if rest:
            calls.append(["--systems", ",".join(rest)] + flags +
                         (["--extra", extra] + ([] if rescore else ["--extra-also"]) if extra else []))
        if "mtrans" in systems and not rescore:
            calls.append(["--systems", "mtrans"])
        code = 0
        with open(log, "a", encoding="utf-8") as fh:
            for c in calls:
                code = code or subprocess.call([sys.executable, "-m", "src.poc.mh_cls"] + common + c,
                                               cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                                               env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
                                                    **env, **child_env()})
        say(f"DONE {entry} exit={code} {time.time() - t:.0f}s")
        pending.remove(nxt)
        models_bar.update(1)
        subprocess.call([sys.executable, "-m", "src.poc.mh_report"], cwd=ROOT, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    models_bar.close()
    say("ALL DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="zeroshot,mlora")
    ap.add_argument("--first", default="", help="'priority' or a comma list of repo names to run first")
    ap.add_argument("--pool", choices=["main", "scale"], default="main", help="main = the 14 models; scale = Qwen3-8B")
    ap.add_argument("--only", help="comma list of repo or short names to run (default: the whole pool)")
    ap.add_argument("--extra", help="comma list of extra item files (e.g. data/gold/items.jsonl,data/poc/mech/swap/items.jsonl)")
    ap.add_argument("--train-seed", type=int, help="replicate runs: LoRA seed (folds stay fixed)")
    ap.add_argument("--out-root", help="replicate runs: output root, e.g. data/poc/seeds/s2028")
    ap.add_argument("--max-wait-h", type=float, default=6)
    ap.add_argument("--save-adapters", action="store_true", help="keep every fold adapter (needed for --rescore)")
    ap.add_argument("--rescore", action="store_true", help="score --extra with saved fold adapters, no training")
    a = ap.parse_args()
    main(a.systems.split(","), PRIORITY if a.first == "priority" else [x for x in a.first.split(",") if x],
         max_wait_s=int(a.max_wait_h * 3600), pool=SCALE if a.pool == "scale" else POOL, extra=a.extra,
         only=set(a.only.split(",")) if a.only else None, train_seed=a.train_seed, out_root=a.out_root,
         save_adapters=a.save_adapters, rescore=a.rescore)
