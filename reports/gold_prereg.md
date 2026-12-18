# Gold check: do models do worse on native-corrected dialect text than on the Gemini drafts?

Written 2026-11-22, after the text-level import (reports/gold_text.md) and before any model has scored a gold text.

## Data

`data/gold/items.jsonl`, the round-1 corrections that differ from the draft:

| dialect | scenarios corrected | correctors |
|---|---|---|
| Chittagong | 20 | 2 |
| Sylhet | 19 | 2 |
| Noakhali | 15 | 1 |

- **Noakhali corrector p1 is excluded.** All 201 of their cells are identical to the draft, so they are counted as not reviewed.
- **Gold versions:** 91 in total. Each comes with the Standard seed and the silver draft of the same scenario.
- **No complete triplets,** so the triplet ranking test cannot be used. Ranking is measured across items instead (below).

## What the text check already shows

- Gold text is further from Standard than the draft: Δ chrF++ −5.5 [−7.0, −4.1]; the draft was closer in 74 of 91 items.
- Chittagong was rewritten most (chrF++ gold vs draft about 30–36). Sylhet and Noakhali about 63–80.

## Primary outcome

Risk-tier accuracy on gold text minus accuracy on the silver draft of the same scenario.

- **Readers:** M (`mlora`) and D→M (`vthenm`) on all 14 models.
- **Test:** paired over gold versions, bootstrap over scenarios, pooled as the mean over models.
- **Prediction:** gold < silver for both readers. The Standard-trained readers lose more on text that is further from Standard.

## Secondary outcomes (descriptive, small n)

- **Across-item ranking accuracy:** riskiness = score(high) − score(low); share of pairs of items with different gold tiers that are ordered correctly. Compared across Standard, silver and gold on the same scenarios.
- **High-risk recall** on Standard, silver and gold. Only about 29 high-risk gold versions exist.
- **Per dialect.** Prediction: the largest drop is in Chittagong, where the text changed most.
- **Other readers:** control→M, M-dia, M-both, cue-dropout variants, and the frozen probes (`probe_std`, `probe_dia`).
- **Cue type:** hinted vs explicit, descriptive only.

## Not claimed from this check

- **No significance claims per dialect,** given about 15–20 scenarios each.
- **No swap test on gold text.** The drafted cue phrases survive verbatim in only 2–49% of corrected texts, so it needs the round-2 cue marking first.
