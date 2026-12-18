# Rerunning everything on the BRAC DGX Spark

The target machine: 20-core ARM CPU, NVIDIA GB10 GPU, 128 GB unified memory, 4 TB disk. It runs Linux (DGX OS).

This package holds all the code from day 1, the inputs it needs, and one script (`run_all.sh`) that rebuilds every result in order. No paid API call is made.

- **Reused from data/:** the Gemini dialect drafts and the Gemini MT outputs.
- **Retrained:** everything else.

What the project is and what each experiment means: [PAPER_README.md](PAPER_README.md).

## 0. Read this first: what the corrections cover today

`data/gold/all_dialects.xlsx` is the returned correction file, imported on 2026-11-22. Report: [reports/gold_text.md](reports/gold_text.md).

| dialect | corrected items | correctors |
|---|---|---|
| Chittagong | 20 | 2 |
| Sylhet | 19 | 2 |
| Noakhali | 15 | 1 |
| Barishal, Mymensingh | none | – |

- **Noakhali Person 1:** all 201 cells are identical to the Gemini draft, so they count as not corrected. If that person really approved all 201 unchanged, set `gold.include_unchanged: true` in config.yaml.
- **Coverage:** about 55 of 1,005 dialect items, with no complete low/mid/high triplet. So the main pipeline still runs on the Gemini drafts (5 dialects, complete). The gold texts are scored as an **extra test set** by every reader, and `reports/gold_eval.md` compares Standard, draft and gold on the same scenarios.
- **When more corrections come back:** see §6. No retraining is needed.

## 1. Copy and unpack

```
# on the Spark, e.g. in your home folder
unzip dialect-mh-bracu-*.zip -d ~/
cd ~/dialect-mh
export DMH_MODELS=~/dmh_models        # where the models (~60 GB), adapters and feature caches go; put it in ~/.bashrc
```

Disk needed: about 200 GB in total, about 250 GB with Qwen3-8B:
- models: about 60 GB;
- saved fold adapters: about 40 MB per fold for a 0.6B model, up to about 200 MB for 3B; 60–80 GB in all;
- feature caches: about 40 GB.

**Data safety:** the zip contains the seed messages and dialect texts. Do not put it, or the unpacked folder, in any public place (public GitHub, public cloud links).

## 2. Set up (one time, about 30 min)

**Option A, recommended** (NVIDIA's own fine-tuning guide for this machine uses this container):

```
docker run --gpus all -it --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v ~/dialect-mh:/work -v ~/dmh_models:/models -e DMH_MODELS=/models -w /work \
  nvcr.io/nvidia/pytorch:25.11-py3
bash setup/setup_spark.sh
```

**Option B,** no container (PyTorch from the official CUDA 13 ARM wheels):

```
bash setup/setup_spark.sh
```

Both options create `.venv/`:
- transformers 4.57.1 for 12 of the models;
- `.pylibs5/` with transformers 5.22.2, for Qwen3.5 only, exactly as on the Windows machine.

The script ends with `setup/check_env.py`, which must print `ALL OK`.

**Then add your Hugging Face token** to `.env` (the gated Llama and Gemma models need it):

```
HF_TOKEN_POC=hf_...
```

You must also accept the licences on huggingface.co for meta-llama/Llama-3.2-1B-Instruct, meta-llama/Llama-3.2-3B-Instruct, google/gemma-3-1b-it and google/gemma-2-2b-it.

## 3. Smoke run first (about an hour)

```
source .venv/bin/activate
bash run_all.sh smoke
```

It does the following:
1. checks the environment and runs the offline tests;
2. rebuilds the seeds, imports the gold file and builds the swap set;
3. trains M on Qwen3-0.6B (5 folds);
4. scores the gold and swap sets, runs a probe, and writes `reports/smoke_gold_eval.md`.

The last lines it prints show the time per fold. Multiply by about 8 systems × 14 models to estimate the full run.

## 4. The full run (several days; resumable)

Run inside `tmux` so it survives a closed laptop or a dropped SSH connection:

```
tmux new -s dmh                 # detach with Ctrl-b d; come back with: tmux attach -t dmh
source .venv/bin/activate
bash run_all.sh 2>&1 | tee -a data/run_all/run_all.log
```

With the container: start `tmux` on the host first, then `docker run ...` inside it.

**Stages, in order.** Each is logged to `data/run_all/logs/<stage>.log` and marked done in `data/run_all/<stage>.done`.

| stage | what it rebuilds | paper part |
|---|---|---|
| `check`, `tests` | environment, offline tests | |
| `data` | seeds, gold import + [reports/gold_text.md](reports/gold_text.md), swap set | Part 1 |
| `mt_report` | Vashantor MT baselines from the saved outputs | Part 1, §4.4 |
| `models` | downloads 14 models, builds BanglaLLama-merged | |
| `poc` | all fine-tuned systems on 14 models (zero-shot, D, M, D→M, control→M, translate→M, M-dia, M-both, cue dropout); every fold also scores the gold and swap sets; every fold adapter is saved | E1–E4, E9 |
| `deadends` | layer-restricted LoRA on the 3 Stage-0 models | E6 |
| `align` | dialect–Standard alignment per layer | E6 |
| `probes` | frozen-model probes, all layers and views | E5 |
| `swap` | probes on the swap set and on the gold set | E7, gold |
| `analysis` | swap report, explicit-vs-hinted, cue-dropout verdict, gold check, exploratory controls | E7, E8, E9, gold |

**If something stops:** run `bash run_all.sh` again. Finished stages, models and folds are skipped. To redo one stage: `FORCE=1 bash run_all.sh <stage>`.

**Progress:**
- `tail -f data/run_all/run_all.log`
- per model: `tail -f data/poc/logs/mh_<model>.log`

## 5. Optional stages (worth it on this machine)

```
SCALE=1 bash run_all.sh scale              # Qwen3-8B through everything (reviewers will ask about scale)
SEEDS="2028 2029" bash run_all.sh seeds    # 2 more training seeds on the 3 Stage-0 models -> reports/seeds/
MT=1 bash run_all.sh mt                    # retrain the BanglaT5 / TigerLLM MT baselines (Gemini outputs reused)
```

## 6. When more corrections come back

1. Replace `data/gold/all_dialects.xlsx`, keeping the same layout.
2. If a header changed, edit `gold:` in config.yaml.
3. Run:

   ```
   bash run_all.sh rescore
   ```

This re-imports the file and scores the new gold set with the saved fold adapters, without retraining. It then reruns the probes on the gold set and rewrites `reports/gold_eval.md`.

**When gold covers whole triplets** (all 3 risk versions of a situation), the triplet ranking test and the swap test become possible on gold. The swap test also needs the risk words marked on the corrected text (round 2).

## 7. What to send back

The whole `reports/` folder: small text files, no data rows. The pre-registrations are already in it:
- `cuedrop_prereg.md`
- `gold_prereg.md`

Results from the Windows run are kept in `reports/previous_windows_silver/` for comparison. Numbers will not match exactly, because of the different GPU and kernels. Compare patterns, not decimals.
