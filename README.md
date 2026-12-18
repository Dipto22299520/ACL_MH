# dialect-mh — Phase 2: dialect drafts of the mental-health seed scenarios

> **What the paper is, how it is built and what we found so far: [PAPER_README.md](PAPER_README.md).**
> This file is the engineering guide to the pipeline.

Turns the Standard Bangla seed scenarios (`mh_seed_scenarios_v0.1.xlsx`) into dialect drafts
with Gemini 3.1 Flash-Lite (via OpenRouter). Native speakers then correct every draft.
Spec: `../guideline (2).md`.

## Setup

```
pip install -r requirements.txt
copy .env.example .env      # then paste OPENROUTER_API_KEY=... into .env (git-ignored, never logged)
python -m pytest -q tests   # offline tests: fake API, no key, no spend
```

## Money safety

* Every paid call first reserves its worst-case cost (estimated prompt tokens + `max_tokens` at
  the output price). It only runs if that fits under **both** the stage cap and `budget.total_usd`.
* Caps are cumulative: spend is read back from `data/ledger.jsonl` (one line per paid call).
* `budget.pilot_usd` and `budget.full_usd` are `null` by default, which means those stages cannot spend.
  Pilot and full also need `--confirm-spend` on the command line.
* HTTP 401 (bad key) or 402 (no credit) stops the run at once.
* `python -m src.check` and `--dry-run` make no paid calls.

## Stages

| step | command | spends? |
|---|---|---|
| inspect seeds | `python -m src.seeds inspect` → `reports/seed_inspect.md` | no |
| pre-flight | `python -m src.check` (model, live price, key credit, budget) | no |
| **smoke** | `python -m src.smoke` = check → 3 calls (triplet T01 × chittagong) → flags → `reports/smoke_v1.md` | ≈ $0.01, cap $0.10 |
| split 🛑 | set `split.r_ratio` + `corpora.sources`, then `python -m src.split` → `reports/split_report.md` | no |
| anchors 🛑 | `python -m src.anchors suggest --dialect X` → owner marks 3–5 rows → `... approve --dialect X` | no |
| pilot estimate | `python -m src.draft --stage pilot --dry-run` | no |
| pilot 🛑 | set `budget.pilot_usd`, then `python -m src.draft --stage pilot --confirm-spend`, `python -m src.flag --stage pilot`, `python -m src.report --stage pilot` | yes |
| full 🛑 | needs final seeds (clinician + native edit done), `seeds.drop_ids`, `budget.full_usd`, then `--stage full --confirm-spend` | yes |

Useful options for `src.draft`: `--limit N` (first N pending items), `--dialects a,b`.

## MT baselines on Vashantor (fine-tuned BanglaT5 vs Gemini)

Data: Vashantor CSV release (Mendeley DOI 10.17632/bj5jgk878b.2), unpacked in
`data/corpora/vashantor/raw/`. Chittagong: 1,875 train / 250 validation / 375 test pairs.

```
# fine-tune (GPU; about 4 s/epoch small, longer for base). Directions: std2dia | dia2std
python -m src.mt.finetune_t5 --model csebuetnlp/banglat5_small --direction std2dia
python -m src.mt.finetune_t5 --model csebuetnlp/banglat5       --direction std2dia
# TigerLLM-1B-it (Gemma 3) with LoRA. Needs newer transformers + peft in a project-local folder:
#   python -m pip install --target .pylibs --no-deps transformers==4.57.1 tokenizers==0.22.1 peft==0.17.1
python -m src.mt.finetune_llm --direction std2dia      # about 55 s/epoch on an RTX 5070 Ti
# Gemini with 8 retrieved train examples per sentence (paid; budget.vashantor_usd)
python -m src.mt.eval_gemini --direction std2dia --limit 5 --confirm-spend   # calibrate first
python -m src.mt.eval_gemini --direction std2dia --confirm-spend
# compare everything -> reports/vashantor_chittagong.md
python -m src.mt.report --dialect chittagong
```

Outputs go to `data/mt/runs/<run>/` (epoch log, test predictions, result.json with every
setting) and `data/mt/preds/` (one predictions file + meta per system, used by the report).
Install `pip install git+https://github.com/csebuetnlp/normalizer` for the official BanglaT5
normaliser; without it a built-in NFKC fallback is used and recorded in the results.

## What the smoke test proves

The smoke run has no corpora or anchors yet, so it runs **zero-shot**. Its dialect text only tests
the plumbing and is never used as data or as few-shot examples. It checks:
* the key, the model ID, thinking (`reasoning.effort`), structured JSON output, and seed passing
* cost per call and tokens per call, including reasoning tokens
* whether a high-risk seed (S003, explicit intent) comes back blocked, empty, or softened
* raw logging, the failure log, resume, flags, and the report

## Outputs

```
data/seeds/seeds.jsonl                 seed export (effective text + labels, clinician overrides applied)
data/seeds/pilot_ids.json              the 27 pilot scenarios (9 whole triplets), fixed once
data/drafts/<stage>/<prompt>/drafts.jsonl     successful drafts (scenario_id only; labels joined later)
data/drafts/<stage>/<prompt>/failures.jsonl   blocked / truncated / empty / invalid / API errors, never dropped
data/drafts/<stage>/<prompt>/flags.jsonl      automatic flags (help for annotators, never auto-fix)
data/drafts/<stage>/<prompt>/runs.jsonl       one line per run: settings, counts, stop reason, library versions
data/raw/<stage>/<call_id>.json        full request + raw response for every API call (paper appendix)
data/ledger.jsonl                      every paid call and its cost
data/prompt_locks.json                 prompt version -> sha256, frozen on first paid run
```

## Rules the code enforces

* Resumable: finished items (same seed-text hash + prompt hash) are never redone. Failed items are retried.
  A seed whose text changes makes its drafts stale, and they are re-drafted.
* A prompt version is locked after its first paid run. To change it, copy it to `prompts/draft_v2.txt`
  and set `draft.prompt_version: v2`.
* Pilot and full refuse to run without approved anchors and Part-R pairs. No invented examples.
* Full refuses while any seed is still `pending`, or when the seed count ≠ `seeds.expected_count`.
* Draft rows store `scenario_id` only. Labels are always joined from the seed file.

## Not built yet (waiting on inputs)

* EMNLP retriever: `src/retrieve.py` uses a char n-gram TF-IDF placeholder until that code arrives.
* LLM-judge fidelity flag: needs the EMNLP judge prompt.
* Pilot agreement (Krippendorff's α, ordinal + bootstrap CI), comprehension questions,
  annotation sheet export/import: next, after the smoke and the owner's answers.
* OpenRouter Batch API (`google/gemini-3.1-flash-lite:batch`, half price) for the full run.

## D/M proof of concept (local GPU, no API spend)

Can a dialect skill and a mental-health skill, learned from separate data, combine?
Task: risk tier (low / mid / high), condition and referral for the 201 seed scenarios, 5 folds by triplet,
tested on Standard Bangla and on the 5 Vashantor dialects (silver Gemini drafts until native speakers correct them).

| system | trained on |
|---|---|
| `zeroshot` | nothing |
| `vlora` (D) | Vashantor dialect → Standard translation only, no mental health |
| `mlora` (M) | mental-health scenarios, Standard only |
| `vthenm` (D→M) | D's adapter merged, then M |
| `cthenm` (control→M) | same Vashantor sentences as Standard → Standard copy, merged, then M |
| `mtrans` | D translates the dialect message, M answers (`mrerun` = same M on raw dialect) |
| `dlora` / `mix` (M-dia / M-both) | mental-health scenarios in dialect / Standard + dialect |

```
python -m src.poc.download_models                       # model pool -> D:\models (--wave 2: Qwen3.5, --wave 3: gated)
python -m src.poc.run_queue --systems zeroshot,mlora,vlora,vthenm,cthenm,mtrans,dlora,mix --first priority
python -m src.poc.mh_report                             # -> reports/poc_mh.md
python -m src.poc.mh_fair                               # -> reports/poc_mh_fair.md (calibrated F1 + triplet ranking test)
```

Results: [reports/poc_mh.md](reports/poc_mh.md) and [reports/poc_mh_fair.md](reports/poc_mh_fair.md).
Data, model outputs and adapters are not in this repository.
