"""Shared helpers: config, paths, jsonl, hashing, .env, console encoding."""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WINDOWS = os.name == "nt"


# ---------------------------------------------------------------- machine paths (models, adapters, feature caches)
def models_dir():
    """Where the model pool lives. DMH_MODELS overrides; default D:\\models on Windows (the original machine),
    else ~/dmh_models. Adapters and feature caches live inside it (_adapters, _feats)."""
    env = os.environ.get("DMH_MODELS") or os.environ.get("POC_MODELS_DIR")
    if env:
        return Path(env).expanduser()
    return Path(r"D:\models") if WINDOWS else Path.home() / "dmh_models"


def adapters_dir():
    return Path(os.environ.get("DMH_ADAPTERS") or models_dir() / "_adapters").expanduser()


def feats_dir():
    return Path(os.environ.get("DMH_FEATS") or models_dir() / "_feats").expanduser()


def default_gpu_fraction():
    """Windows/WDDM spills GPU memory to system RAM instead of failing, so the original runs capped PyTorch at 0.88.
    Linux (and unified-memory machines such as DGX Spark) need no cap: None = leave the allocator alone."""
    env = os.environ.get("DMH_GPU_FRACTION")
    if env:
        return float(env) if env.lower() not in ("none", "0") else None
    return 0.88 if WINDOWS else None


def cap_gpu(fraction):
    if fraction:
        import torch
        torch.cuda.set_per_process_memory_fraction(fraction)

# Windows consoles default to cp1252, which cannot print Bangla.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass


class Config(dict):
    """The parsed config.yaml plus `root` (its folder) and a path() helper."""

    def __init__(self, data, root):
        super().__init__(data)
        self.root = Path(root)

    def path(self, key):
        """Resolve paths.<key> against the config folder."""
        p = Path(self["paths"][key])
        return p if p.is_absolute() else self.root / p


def load_config(path=None):
    path = Path(path or os.environ.get("DMH_CONFIG") or PROJECT_ROOT / "config.yaml")
    with open(path, encoding="utf-8") as f:
        cfg = Config(yaml.safe_load(f), path.parent)
    load_dotenv(cfg.root / ".env")
    return cfg


def load_dotenv(path):
    """Minimal .env reader. Never overrides a variable already set."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def lib_versions():
    """Library versions for the reproducibility record."""
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": sys.version.split()[0]}
    for name in ("requests", "PyYAML", "openpyxl", "jsonschema", "scikit-learn", "numpy"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out
