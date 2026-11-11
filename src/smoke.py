"""One-command smoke test: free check -> 3 tiny paid calls -> flags -> report.

    python -m src.smoke

Spend is capped by budget.smoke_usd (cumulative) and budget.total_usd. Expected cost
for the default smoke (1 triplet x 1 dialect = 3 calls) is about one US cent.
"""
import argparse

from . import check, draft, flag, report
from .common import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    cfg = load_config(ap.parse_args().config)
    if not check.run(cfg):
        raise SystemExit("check failed; fix the items marked FAIL before spending anything.")
    print()
    draft.run(cfg, "smoke")
    print()
    flag.run(cfg, "smoke")
    out, _ = report.build(cfg, "smoke")
    print(f"\nreport -> {out}")


if __name__ == "__main__":
    main()
