# Native corrections of the Gemini drafts (text only)

Generated 2026-11-22T10:13:39+00:00 by `python -m src.curation.import_gold`. chrF++ = character n-gram F-score with word bigrams (sacrebleu, ×100); 100 = identical. CIs: bootstrap over items.

## Coverage

| dialect | corrector | filled cells | changed (gold) | unchanged = identical to the draft | scenarios | complete triplets |
|---|---|---|---|---|---|---|
| chittagong | p1 | 20 | 19 | 1 | 19 | 0 |
| chittagong | p2 | 20 | 20 | 0 | 20 | 0 |
| noakhali | p1 | 201 | 0 | 201 | 0 | 0 |
| noakhali | p2 | 20 | 15 | 5 | 15 | 0 |
| sylhet | p1 | 19 | 19 | 0 | 19 | 0 |
| sylhet | p2 | 19 | 18 | 1 | 18 | 0 |

Gold subset by risk tier and cue type (changed versions):

| dialect | corrector | low / mid / high | explicit / hinted |
|---|---|---|---|
| chittagong | p1 | 7 / 7 / 5 | 8 / 11 |
| chittagong | p2 | 7 / 7 / 6 | 9 / 11 |
| noakhali | p2 | 5 / 5 / 5 | 8 / 7 |
| sylhet | p1 | 6 / 9 / 4 | 13 / 6 |
| sylhet | p2 | 5 / 9 / 4 | 13 / 5 |

## How much did the correctors change?

| dialect | corrector | n | chrF++ gold vs draft (mean) | length gold / draft (words) |
|---|---|---|---|---|
| chittagong | p1 | 19 | 29.9 | 1.25 |
| chittagong | p2 | 20 | 35.8 | 1.26 |
| noakhali | p2 | 15 | 79.8 | 1.02 |
| sylhet | p1 | 19 | 63.1 | 1.01 |
| sylhet | p2 | 18 | 79.7 | 0.98 |

Agreement between the two correctors on the same item (both changed):

| dialect | n | chrF++ corrector 1 vs 2 | chrF++ each vs draft (mean) |
|---|---|---|---|
| chittagong | 19 | 32.0 | 32.8 |
| sylhet | 18 | 62.8 | 71.0 |

## Were the Gemini drafts too close to Standard Bangla? (homogenisation check)

chrF++ of each text against its Standard seed: higher = closer to Standard. Δ = gold − draft (negative = the native correction moved the text away from Standard).

| dialect | corrector | n | draft vs Standard | gold vs Standard | Δ [95% CI] | draft closer to Standard |
|---|---|---|---|---|---|---|
| chittagong | p1 | 19 | 39.7 | 30.3 | -9.4 [-12.9, -6.3] | 17/19 |
| chittagong | p2 | 20 | 39.6 | 34.9 | -4.7 [-7.7, -1.4] | 16/20 |
| noakhali | p2 | 15 | 55.4 | 49.3 | -6.1 [-9.0, -3.8] | 15/15 |
| sylhet | p1 | 19 | 54.6 | 50.7 | -3.9 [-7.0, -0.9] | 12/19 |
| sylhet | p2 | 18 | 54.6 | 51.2 | -3.4 [-5.9, -0.9] | 14/18 |
| **all** | | 91 | | | **-5.5 [-7.0, -4.1]** | 74/91 |

## Did the drafted risk phrases survive?

Share of the draft's dialect cue phrases (Gemini's `cue_spans_dialect`) found verbatim in the corrected text. Low survival means the swap test (src.mech.swap) cannot be rebuilt on gold text without round-2 cue marking.

| dialect | corrector | cue phrases | found verbatim |
|---|---|---|---|
| chittagong | p1 | 47 | 2% |
| chittagong | p2 | 50 | 2% |
| noakhali | p2 | 37 | 49% |
| sylhet | p1 | 49 | 16% |
| sylhet | p2 | 47 | 32% |
