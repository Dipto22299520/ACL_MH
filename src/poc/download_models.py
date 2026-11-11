"""Download the POC model pool to D:\\models (public repos only; no token is sent).

    python -m src.poc.download_models               # wave 1 (works with the pinned transformers 4.57.1)
    python -m src.poc.download_models --wave 2      # needs transformers 5.x (Qwen3.5)
    python -m src.poc.download_models --wave 3      # gated: needs a valid HF token + accepted licences

Weights only (safetensors preferred; .bin only when a repo has no safetensors), plus config and
tokenizer files. Each model lands in D:\\models\\<org>__<name>. Re-running skips finished files.
"""
import argparse
import os
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(os.environ.get("POC_MODELS_DIR", r"D:\models"))
WAVES = {
    1: ["Qwen/Qwen3-0.6B", "md-nishat-008/TigerLLM-1B-it", "hishab/titulm-llama-3.2-1b-v2.0-Instruct-v1.0",
        "BanglaLLM/BanglaLLama-3.2-1b-bangla-alpaca-orca-instruct-v0.0.1", "Qwen/Qwen3-1.7B", "sarvamai/sarvam-1",
        "Qwen/Qwen2.5-3B-Instruct", "hishab/titulm-llama-3.2-3b-v2.0-Instruct-v1.0"],
    2: ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B"],
    3: ["google/gemma-3-1b-it", "google/gemma-2-2b-it", "meta-llama/Llama-3.2-1B-Instruct",
        "meta-llama/Llama-3.2-3B-Instruct", "CohereLabs/tiny-aya-global"],
}
META = ["*.json", "*.model", "*.txt", "*.jinja", "*.tiktoken", "tokenizer*", "*.py"]


def local_dir(repo):
    return ROOT / repo.replace("/", "__")


def fetch(repo, token):
    files = HfApi(token=token).list_repo_files(repo)
    weights = ["*.safetensors"] if any(f.endswith(".safetensors") for f in files) else ["*.bin"]
    t = time.time()
    path = snapshot_download(repo, local_dir=local_dir(repo), token=token, allow_patterns=META + weights,
                             ignore_patterns=["*onnx*", "*gguf*", "original/*", "*.pth", "*.msgpack", "*.h5"])
    size = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()) / 1e9
    print(f"OK   {repo:<62} {size:5.2f} GB  {time.time() - t:6.0f}s -> {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", type=int, default=1)
    ap.add_argument("--repos", help="comma-separated override")
    a = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    # Waves 1-2 are public: send no token (the machine's HF_TOKEN env var is invalid).
    # Wave 3 (gated) uses HF_TOKEN_POC from the git-ignored .env. Never printed.
    token = False
    if a.wave == 3:
        env = Path(__file__).resolve().parents[2] / ".env"
        token = next((ln.split("=", 1)[1].strip() for ln in env.read_text(encoding="utf-8").splitlines()
                      if ln.startswith("HF_TOKEN_POC=")), None)
        if not token:
            raise SystemExit("HF_TOKEN_POC missing from .env")
    for repo in (a.repos.split(",") if a.repos else WAVES[a.wave]):
        try:
            fetch(repo, token)
        except Exception as e:  # keep going; report at the end of the line
            print(f"FAIL {repo:<62} {type(e).__name__}: {str(e).splitlines()[0][:160]}", flush=True)


if __name__ == "__main__":
    main()
