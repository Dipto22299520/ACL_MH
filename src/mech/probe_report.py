"""Probe results next to the fine-tuned classifiers (M, D->M, copy->M) on the same items and folds.

    python -m src.mech.probe_report            # -> reports/mech_probe.md
Reads data/poc/mech/<model>/probe.json (src.mech.probe) and data/poc/mh/<model>/preds_*.jsonl (src.poc.mh_cls).
"""
import argparse
import json
from pathlib import Path

from ..common import load_config, now_iso
from ..poc.mh_fair import std_dia, triplets
from ..poc.mh_report import load, tier_f1

STATE_SYS = {"base": "mlora", "D": "vthenm", "copy": "cthenm"}


def clf(rows, system, dialects):
    rs = rows.get(system)
    if not rs or len({r["fold"] for r in rs}) < 5:
        return None
    f1 = std_dia(rs, dialects, tier_f1)
    tri = triplets(rs, dialects)
    return {"f1": f1, "tri": (100 * sum(v["std"][0] for v in tri.values()) / len(tri),
                              100 * sum(v["dia"][0] for v in tri.values()) / len(tri))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="pmean", help="feature view for the main table")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    dialects = cfg["poc"]["dialects"]
    mech = Path(cfg.path("drafts_dir")).parent / "poc" / "mech"
    mh = Path(cfg.path("drafts_dir")).parent / "poc" / "mh"
    models = []
    for p in sorted(mech.glob("*/probe.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        rows, meta = load(mh / r["name"])
        models.append((meta.get("params", 0), r, rows))
    models.sort(key=lambda m: m[0])

    def dia(r, p, key, layer):
        return sum(r[p][key][d][layer] for d in dialects) / len(dialects)

    L = ["# Layer-wise probes vs fine-tuned classifiers", "", f"Generated {now_iso()} by `python -m src.mech.probe_report`.",
         "", "Frozen model, ridge probe per layer, same items and 5 folds by triplet as `mh_cls`. The layer is picked on "
         "the Standard probe's out-of-fold Standard score only (no dialect data). F1 = risk-tier macro-F1; tri = triplet "
         "pair accuracy (chance 50). Dialect = mean of 5. A constant per-variety shift cannot change a triplet ranking, "
         "so `std_self` and `std_vs` only move F1.", ""]
    for kind in ("free", "pmean", "plast"):
        L += [f"## Base model, feature view `{kind}`", "",
              "| model | layer | probe Std F1 / tri | **probe Std→dia F1 / tri** | +self-centre F1 | +Vashantor shift F1 | "
              "dia-trained F1 / tri | unseen dialect F1 | layer-0 dia-trained F1 | M Std / dia F1 | M Std / dia tri |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r, rows in models:
            s = r["states"].get("base", {}).get(kind)
            if not s:
                continue
            k, n = s["layer_pick"], len(s["std"]["f1"]["standard"]) - 1
            m = clf(rows, "mlora", dialects)
            mtxt = (f"{m['f1'][0]:.1f} / {m['f1'][1]:.1f} | {m['tri'][0]:.1f} / {m['tri'][1]:.1f}" if m else "– | –")
            L.append(f"| {r['name']} | {k}/{n} | {s['std']['f1']['standard'][k]:.1f} / {s['std']['tri']['standard'][k]:.1f} | "
                     f"**{dia(s, 'std', 'f1', k):.1f} / {dia(s, 'std', 'tri', k):.1f}** | {dia(s, 'std_self', 'f1', k):.1f} | "
                     f"{dia(s, 'std_vs', 'f1', k):.1f} | {dia(s, 'dia', 'f1', k):.1f} / {dia(s, 'dia', 'tri', k):.1f} | "
                     f"{dia(s, 'lodo', 'f1', k):.1f} | {dia(s, 'dia', 'f1', 0):.1f} | {mtxt} |")
        L.append("")
    L += [f"## States (feature view `{a.kind}`): does D or the copy control change what a Standard-trained probe reads?", "",
          "Probe = Standard-trained probe on dialect, at the layer picked on Standard. Classifier = the fine-tuned system on "
          "the same state (base → M, D → D→M, copy → copy→M).", "",
          "| model | state | probe Std / dia tri | probe dia F1 | classifier Std / dia tri | classifier dia F1 |",
          "|---|---|---|---|---|---|"]
    for _, r, rows in models:
        for state, system in STATE_SYS.items():
            s = r["states"].get(state, {}).get(a.kind)
            if not s:
                continue
            k = s["layer_pick"]
            c = clf(rows, system, dialects)
            ctxt = f"{c['tri'][0]:.1f} / {c['tri'][1]:.1f} | {c['f1'][1]:.1f}" if c else "– | –"
            L.append(f"| {r['name']} | {state} | {s['std']['tri']['standard'][k]:.1f} / {dia(s, 'std', 'tri', k):.1f} | "
                     f"{dia(s, 'std', 'f1', k):.1f} | {ctxt} |")
    out = Path("reports") / "mech_probe.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
