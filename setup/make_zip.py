"""Build the rerun package: code + inputs for the BRAC DGX Spark (no secrets, no old model outputs).

    python setup/make_zip.py            # -> ../dialect-mh-bracu-<date>.zip

Allow-list, not deny-list: only the paths below go in. Reports from the Windows run move to
reports/previous_windows_silver/ (the rerun writes fresh ones); pre-registrations stay in reports/.
Refuses to finish if a file looks like it holds a key or token.
"""
import re
import sys
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOP = ["README.md", "PAPER_README.md", "RERUN.md", "COLAB.md", "config.yaml", "requirements.txt", "run_all.sh", ".env.example",
       ".gitignore"]
DIRS = ["src", "prompts", "tests", "setup",
        "data/seeds", "data/gold", "data/drafts", "data/curation", "data/corpora", "data/anchors", "data/raw",
        "data/mt/preds", "data/mt/logs"]
FILES = ["data/ledger.jsonl", "data/prompt_locks.json"]
KEEP_IN_REPORTS = re.compile(r"prereg")  # inputs to the rerun, not outputs
SKIP = re.compile(r"(__pycache__|\.pyc$|\.pytest_cache|(^|/)\.env$)")
SECRET = re.compile(r"(hf_[A-Za-z0-9]{30,}|sk-or-v1-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_\-]{30,})")


def files():
    for t in TOP + FILES:
        p = ROOT / t
        if p.exists():
            yield p, t
    for d in DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            rel = p.relative_to(ROOT).as_posix()
            if p.is_file() and not SKIP.search(rel):
                yield p, rel
    for p in sorted((ROOT / "reports").rglob("*")):
        if p.is_file():
            rel = p.relative_to(ROOT / "reports").as_posix()
            yield p, f"reports/{rel}" if KEEP_IN_REPORTS.search(rel) else f"reports/previous_windows_silver/{rel}"


def main():
    out = ROOT.parent / f"dialect-mh-{date.today().isoformat()}.zip"
    n, size, bad = 0, 0, []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p, arc in files():
            if p.suffix in (".py", ".md", ".txt", ".yaml", ".sh", ".json", ".jsonl", ".example", ".csv"):
                txt = p.read_text(encoding="utf-8", errors="replace")
                if SECRET.search(txt):
                    bad.append(arc)
                    continue
            info = zipfile.ZipInfo.from_file(p, f"dialect-mh/{arc}")
            if arc.endswith(".sh"):
                info.external_attr = 0o755 << 16  # executable on Linux
            with open(p, "rb") as fh:
                z.writestr(info, fh.read(), zipfile.ZIP_DEFLATED)
            n, size = n + 1, size + p.stat().st_size
    if bad:
        out.unlink()
        sys.exit("refused: possible secrets in " + ", ".join(bad))
    print(f"{out}  {n} files, {size / 1e6:.1f} MB unpacked, {out.stat().st_size / 1e6:.1f} MB zipped")


if __name__ == "__main__":
    main()
