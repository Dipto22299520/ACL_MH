"""Move work between machines when the models are split over several (DGX + Colab L4s). See COLAB.md.

One layout everywhere (a folder or a .tar):  repo/...      files under the project folder (data/poc/...)
                                             adapters/...  files under adapters_dir()  ($DMH_MODELS/_adapters)
                                             feats/...     files under feats_dir()     ($DMH_MODELS/_feats)
                                             logs/...      stage logs and markers (never unpacked over a main run)

    # DGX, once: what the helpers need from the DGX's finished pass A (so they do not redo it)
    python setup/sync.py handoff --models Qwen3-1.7B,gemma-2-2b-it,... --out handoff.tar
    # helper (the Colab notebook calls these)
    python setup/sync.py unpack handoff.tar --models Qwen3-1.7B,...      # only this helper's models
    python setup/sync.py restore --src <drive>/results/L4-1 --models ...  # after a disconnect
    python setup/sync.py mirror  --dst <drive>/results/L4-1 --models ... --since <unix time>
    python setup/sync.py pack    --src <drive>/results/L4-1 --out <drive>/results/L4-1-results.tar
    # DGX, at the end, for every helper's tar; then: bash run_all.sh collect
    python setup/sync.py unpack L4-1-results.tar

The handoff leaves out every prediction of the systems the helper retrains (M, D->M, both cue-dropout variants,
control->M), so each paired comparison is trained on one machine. The D and control adapters travel with it.
"""
import argparse
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import adapters_dir, feats_dir  # noqa: E402

RETRAIN = ("mlora", "vthenm", "mlora_cd50", "vthenm_cd50", "cthenm")  # redone on the helper
PASS_B = ("mlora", "vthenm", "mlora_cd50", "vthenm_cd50")
EXTRA_TAGS = ("gold", "swap")
FOLDS = 5


def pass_b_complete(names_in_tar, m):
    """every fold of every pass-B system, with both extra sets, is in the archive for model m"""
    base = f"repo/data/poc/mh/{m}/"
    need = [f"{base}preds_{s}_f{k}.jsonl" for s in PASS_B for k in range(FOLDS)]
    need += [f"{base}extra/{t}_{s}_f{k}.jsonl" for t in EXTRA_TAGS for s in PASS_B for k in range(FOLDS)]
    return all(n in names_in_tar for n in need)


def homes():
    return {"repo": ROOT, "adapters": adapters_dir(), "feats": feats_dir()}


def names(arg):
    return [x.strip() for x in (arg or "").split(",") if x.strip()]


def is_retrained(rel):
    """rel = path inside data/poc/mh/<model>/"""
    f = rel.split("/")[-1]
    if not f.endswith(".jsonl") or "_f" not in f:
        return False
    stem = f.rsplit("_f", 1)[0]
    if rel.startswith("extra/"):
        stem = stem.split("_", 1)[1] if "_" in stem else stem  # drop the extra-set tag (gold_, swap_)
    else:
        stem = stem[len("preds_"):] if stem.startswith("preds_") else stem
    return stem in RETRAIN


def model_files(models, since=None, kinds=("repo", "adapters", "feats"), handoff=False, folds=True, feats=True):
    """(archive name, local path) of every file that belongs to these models"""
    h = homes()
    for m in models:
        trees = []
        if "repo" in kinds:
            trees += [("repo", f"data/poc/mh/{m}"), ("repo", f"data/poc/mech/{m}")]
        if "adapters" in kinds:
            trees += [("adapters", f"{m}/vashantor"), ("adapters", f"{m}/stdcopy")]  # D and control adapters
            if folds and not handoff:
                trees += [("adapters", f"{m}/folds")]
        if "feats" in kinds and feats and not handoff:
            trees += [("feats", f"{m}/base.pt")]
        for home, rel in trees:
            base = h[home] / rel
            paths = [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file()) if base.exists() else []
            for p in paths:
                inner = p.relative_to(h[home]).as_posix()
                if handoff and home == "repo" and inner.startswith(f"data/poc/mh/{m}/"):
                    if is_retrained(inner[len(f"data/poc/mh/{m}/"):]):
                        continue
                if since is not None and p.stat().st_mtime <= since:
                    continue
                yield f"{home}/{inner}", p
        log = ROOT / "data/poc/logs" / f"mh_{m}.log"
        if "repo" in kinds and log.exists() and (since is None or log.stat().st_mtime > since):
            yield f"repo/data/poc/logs/mh_{m}.log", log


def run_markers(since=None):
    run = ROOT / "data/run_all"
    for p in sorted(run.rglob("*")) if run.exists() else []:
        if p.is_file() and (since is None or p.stat().st_mtime > since):
            yield f"logs/run_all/{p.relative_to(run).as_posix()}", p


def copy_if_changed(src, dst):
    if dst.exists() and dst.stat().st_size == src.stat().st_size and int(dst.stat().st_mtime) >= int(src.stat().st_mtime):
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return True


def local_target(arc):
    home, _, rel = arc.partition("/")
    h = homes()
    if home in h:
        return h[home] / rel
    if home == "logs" and rel.startswith("run_all/"):
        return ROOT / "data" / rel
    return None


def safe(arc):
    return arc and not arc.startswith("/") and ".." not in Path(arc).parts and ":" not in arc


def keep_model(arc, models):
    if not models:
        return True
    parts = arc.split("/")
    if parts[0] == "repo":
        if parts[1:4] in (["data", "poc", "mh"], ["data", "poc", "mech"]) and len(parts) > 4:
            return parts[4] in models
        if parts[1:4] == ["data", "poc", "logs"]:
            return parts[-1] in {f"mh_{m}.log" for m in models}
        return False  # reports, stage markers, inputs: never from another machine when unpacking by model
    if parts[0] in ("adapters", "feats"):
        return len(parts) > 1 and parts[1] in models
    return parts[0] != "logs"


# ------------------------------------------------------------------ commands
def cmd_handoff(a):
    models = names(a.models)
    out = Path(a.out)
    n = size = 0
    missing = [m for m in models if not (adapters_dir() / m / "vashantor" / "adapter_config.json").exists()]
    with tarfile.open(out, "w") as t:
        for arc, p in model_files(models, kinds=("repo", "adapters"), handoff=True):
            t.add(p, arcname=arc)
            n, size = n + 1, size + p.stat().st_size
    print(f"{out}: {n} files, {size / 1e9:.2f} GB for {len(models)} models (predictions of {', '.join(RETRAIN)} left out)")
    if missing:
        print(f"WARN no D adapter yet for: {', '.join(missing)} (the helper will train pass A for these itself)")


def cmd_unpack(a):
    models = set(names(a.models))
    n = skipped = 0
    drop = set()  # models whose pass B is unfinished in the archive: its retrained systems are left out
    if a.drop_incomplete:
        with tarfile.open(a.tar) as t:
            all_names = set(t.getnames())
        in_tar = {x.split("/")[4] for x in all_names if x.startswith("repo/data/poc/mh/") and x.count("/") >= 5}
        for m in sorted(in_tar & models if models else in_tar):
            done = pass_b_complete(all_names, m)
            print(f"   {m}: pass B {'finished there, kept whole' if done else 'not finished there: ' + ', '.join(RETRAIN) + ' will be trained here'}")
            if not done:
                drop.add(m)
    with tarfile.open(a.tar) as t:
        for mem in t:
            if not mem.isfile() or not safe(mem.name):
                continue
            parts = mem.name.split("/")
            if drop and parts[0] == "repo" and parts[1:4] == ["data", "poc", "mh"] and len(parts) > 5 \
                    and parts[4] in drop and is_retrained("/".join(parts[5:])):
                continue
            if drop and parts[0] == "adapters" and len(parts) > 3 and parts[1] in drop and parts[2] == "folds" \
                    and parts[3] in RETRAIN:
                continue
            if mem.name.startswith("logs/") and not a.with_logs:
                continue
            if not keep_model(mem.name, models):
                continue
            dst = local_target(mem.name)
            if dst is None:
                continue
            if a.keep_newer and dst.exists() and dst.stat().st_mtime >= mem.mtime:
                skipped += 1
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            with t.extractfile(mem) as src, open(dst, "wb") as fh:
                shutil.copyfileobj(src, fh, 1 << 20)
            os.utime(dst, (mem.mtime, mem.mtime))
            n += 1
    print(f"unpacked {n} files from {a.tar}" + (f" ({skipped} newer here, kept)" if skipped else ""))


def cmd_mirror(a):
    models = names(a.models)
    dst = Path(a.dst)
    n = size = 0
    items = list(model_files(models, since=a.since, folds=not a.no_folds, feats=not a.no_feats))
    items += list(run_markers(since=a.since))
    for arc, p in items:
        if copy_if_changed(p, dst / arc):
            n, size = n + 1, size + p.stat().st_size
    print(f"mirror {time.strftime('%H:%M')}: {n} new/changed files, {size / 1e6:.0f} MB -> {dst}", flush=True)


def cmd_restore(a):
    src = Path(a.src)
    if not src.exists():
        print(f"nothing to restore ({src} does not exist yet)")
        return
    models = set(names(a.models))
    n = 0
    for p in sorted(src.rglob("*")):
        if not p.is_file() or p.name.endswith(".part"):
            continue
        arc = p.relative_to(src).as_posix()
        # never restore markers for stages a fresh machine must redo (downloads, environment)
        if arc.startswith("logs/run_all/") and p.name in ("models.done", "check.done", "tests.done", "data.done"):
            continue
        if not keep_model(arc, models):
            continue
        dst = local_target(arc)
        if dst is not None and copy_if_changed(p, dst):
            n += 1
    print(f"restored {n} files from {src}")


def cmd_pack(a):
    src, out = Path(a.src), Path(a.out)
    n = size = 0
    tmp = out.with_name(out.name + ".part")
    with tarfile.open(tmp, "w") as t:
        for p in sorted(src.rglob("*")):
            if p.is_file() and not p.name.endswith(".part"):
                t.add(p, arcname=p.relative_to(src).as_posix())
                n, size = n + 1, size + p.stat().st_size
    os.replace(tmp, out)
    print(f"{out}: {n} files, {size / 1e9:.2f} GB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("handoff")
    p.add_argument("--models", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("unpack")
    p.add_argument("tar")
    p.add_argument("--models", help="only these models (default: all in the tar)")
    p.add_argument("--keep-newer", action="store_true", help="do not overwrite files that are newer here")
    p.add_argument("--with-logs", action="store_true", help="also restore stage markers (helpers only)")
    p.add_argument("--drop-incomplete", action="store_true",
                   help="models whose pass B is unfinished in the archive: leave out their retrained systems")
    p = sub.add_parser("mirror")
    p.add_argument("--dst", required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--since", type=float, help="only files changed after this unix time")
    p.add_argument("--no-folds", action="store_true", help="leave the fold adapters out (saves Drive space)")
    p.add_argument("--no-feats", action="store_true", help="leave base.pt feature caches out")
    p = sub.add_parser("restore")
    p.add_argument("--src", required=True)
    p.add_argument("--models", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"handoff": cmd_handoff, "unpack": cmd_unpack, "mirror": cmd_mirror, "restore": cmd_restore, "pack": cmd_pack}[a.cmd](a)


if __name__ == "__main__":
    main()
