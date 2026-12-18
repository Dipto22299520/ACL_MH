"""Compare mitigation runs with M on the same folds, using the POC report's metrics.

    python -m src.mech.compare --models Qwen3-1.7B,gemma-2-2b-it,Llama-3.2-3B-Instruct --systems mlora,mupper50,mlower50
Prints one markdown table; nothing is written.
"""
import argparse
from pathlib import Path

from ..common import load_config
from ..poc.mh_fair import boot, std_dia, triplets
from ..poc.mh_report import high_recall, load, tier_f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--systems", default="mlora,mupper50,mlower50")
    ap.add_argument("--ref", default="mlora", help="system the differences are taken against")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    root = Path(cfg.path("drafts_dir")).parent / "poc" / "mh"
    dialects = cfg["poc"]["dialects"]
    systems = a.systems.split(",")
    print("| model | system | risk F1 Std / dia | high-risk recall Std / dia | triplet pairs Std / dia | "
          f"triplet dia − {a.ref} (95% CI) | F1 dia − {a.ref} |")
    print("|---|---|---|---|---|---|---|")
    for name in a.models.split(","):
        rows, _ = load(root / name)
        ref = rows.get(a.ref)
        ref_tri = triplets(ref, dialects) if ref else {}
        ref_f1 = std_dia(ref, dialects, tier_f1)[1] if ref else None
        for s in systems:
            rs = rows.get(s)
            if not rs or len({r["fold"] for r in rs}) < 5:
                print(f"| {name} | {s} | not run (or incomplete) | | | | |")
                continue
            f1 = std_dia(rs, dialects, tier_f1)
            rec = std_dia(rs, dialects, high_recall)
            tri = triplets(rs, dialects)
            ts = sum(v["std"][0] for v in tri.values()) / len(tri)
            td = sum(v["dia"][0] for v in tri.values()) / len(tri)
            if ref and s != a.ref:
                common = sorted(set(tri) & set(ref_tri))
                m, lo, hi = boot([tri[t]["dia"][0] - ref_tri[t]["dia"][0] for t in common])
                diff, df1 = f"{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]", f"{f1[1] - ref_f1:+.1f}"
            else:
                diff, df1 = "–", "–"
            print(f"| {name} | {s} | {f1[0]:.1f} / {f1[1]:.1f} | {rec[0]:.0f} / {rec[1]:.0f} | "
                  f"{100 * ts:.1f} / {100 * td:.1f} | {diff} | {df1} |")


if __name__ == "__main__":
    main()
