# Exploratory scripts (not part of the main pipeline)

These scripts produced numbers quoted in PAPER_README.md. They read outputs that the main pipeline has already
written. Run them from the repo root.

| script | what it reproduces | command |
|---|---|---|
| `offsets.py` | One model: are the dialect offsets shared, and does shifting fix an unseen dialect? (E6) | `python -m src.mech.extra.offsets Qwen3-1.7B` |
| `offsets_all.py` | The same check as a table over all models (E6; raw-space cosines) | `python -m src.mech.extra.offsets_all` |
| `control.py` | **The control that retracted "dialect is a direction"** (char noise, shuffled words; E6) | `python -m src.mech.extra.control $DMH_MODELS/Qwen__Qwen3-1.7B` |
| `explore_align.py` | Alignment gain vs D→M gain across models (exploratory correlation; E6). Needs pandas, scipy, statsmodels | `python src/mech/extra/explore_align.py` |
| `swap_pool.py` | Swap contrasts pooled over models, and the cue-share fairness check (E7) | `python src/mech/extra/swap_pool.py` |
| `swap_dm.py` | Swap contrasts, M vs D→M, paired (E7) | `python src/mech/extra/swap_dm.py` |

`control.py` loads the model on the GPU. The other scripts read cached features or predictions only.
