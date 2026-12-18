# Running part of the rerun on Colab (for co-authors)

We are splitting the remaining GPU work across the BRAC DGX and three Colab L4 GPUs so it finishes in about a day instead of several. Each person runs **one group of models** with one notebook. You do not need to know the code.

## Who does what

| machine | who | models |
|---|---|---|
| DGX | whoever runs the DGX | Qwen3-0.6B, gemma-3-1b-it, TigerLLM-1B-it, Qwen3.5-0.8B, Qwen3.5-2B |
| **L4-1** | co-author A | Qwen3-1.7B, BanglaLLama-1B, TituLLM-3B (no Hugging Face login needed) |
| **L4-2** | co-author B | gemma-2-2b-it, sarvam-1, Llama-3.2-1B, TituLLM-1B (needs Gemma and Llama licences) |
| **L4-3** | co-author C | Llama-3.2-3B, Qwen2.5-3B (needs the Llama licence) |

A group must be run by **one person only**. Two sessions on the same group would overwrite each other's files on Drive.

Rough cost per group: **10–20 hours of L4 time, about 50–100 Colab compute units.** Colab Pro gives 100 units a month. L4-3 is the heaviest group, so give it to the account with the most units.

## One-time setup (15 minutes; do it today)

1. **Drive folder.** The owner shares the Drive folder `dialect-mh-run` with you by email, as Editor. Never use "anyone with the link": it contains the clinician data.
   - Open it in Drive, then **Organize → Add shortcut → My Drive**. The notebook looks for `MyDrive/dialect-mh-run`.
   - The folder contains `dialect-mh-<date>.zip`, `colab_run.ipynb`, `COLAB.md`, `handoff/`, and `results/`.
2. **Colab.** You need Colab Pro or bought compute units; the free tier has no L4.
3. **Hugging Face (L4-2 and L4-3 only).** Licence requests for Llama can take hours to be approved, so do this first.
   - Log in at huggingface.co and accept the licence on each model page your group needs:
     - L4-2: `google/gemma-2-2b-it` and `meta-llama/Llama-3.2-1B-Instruct`
     - L4-3: `meta-llama/Llama-3.2-3B-Instruct`
   - Wait until each page says you have access.
   - Create a **read** token under Settings → Access Tokens.
   - Never paste the token into a notebook cell, a chat, or a file. It goes only into the Colab secret (step 3 of Running).

## Running

1. In Drive, double-click `colab_run.ipynb` → **Open with Google Colaboratory**.
2. **Runtime → Change runtime type → L4 GPU → Save.**
3. L4-2 and L4-3 only: click the **key icon** on the left → **Add new secret**, name `HF_TOKEN_POC`, value = your token, and switch **Notebook access** on.
4. In cell 1, set **GROUP** to your group.
5. **Runtime → Run all.** When asked, allow Drive access with the account that has the shortcut.
6. Leave the tab open, with the computer on and not sleeping. It runs for many hours.
   - Cell 6 prints one line per stage and per fold.
   - Every 15 minutes the finished work is copied to `results/<group>/` on Drive.

**If Colab disconnects** (closed tab, timeout, no GPU available): reconnect, pick the L4 again, and **Run all**. The notebook restores your group's results from Drive and skips everything already finished. Only the fold that was running is lost.

**When it finishes**, the last cell:
- writes `results/<group>-results.tar` to Drive;
- prints `FINISHED`;
- disconnects the runtime, so it stops using units.

Tell the DGX person it is done.

**If a cell fails**, copy the last ~30 lines of its output and send them to the owner. Do not edit the code. Running again is always safe.

**Your first fold time** appears about 10–15 minutes into cell 6, as a line with `fold 0`. Send it to the owner: it sets the real time estimate.

## Drive space

Each group writes about 5–15 GB to Drive. Most of that is the fold adapters, which let us score new dialect corrections later without retraining. The files count against the Drive quota of the person who runs the group.

If you are short of space, untick `KEEP_FOLD_ADAPTERS` in cell 1 before starting. **Leave `KEEP_BASE_FEATS` on:** the DGX analysis needs those files.

## For the DGX person

Before the helpers start:

1. Get the new code onto the DGX: `run_all.sh`, `setup/sync.py`, `setup/check_env.py`, `src/poc/download_models.py`.
2. Stop the current `run_all.sh` (Ctrl-C in its tmux window). At most the fold in progress is lost.
3. Make the handoff file. It holds the finished pass-A work and the D/control adapters for the helpers' models, so they do not redo it:
   ```bash
   python setup/sync.py handoff --out handoff.tar --models \
   Qwen3-1.7B,BanglaLLama-3.2-1b-instruct-merged,titulm-llama-3.2-3b-v2.0-Instruct-v1.0,gemma-2-2b-it,sarvam-1,Llama-3.2-1B-Instruct,titulm-llama-3.2-1b-v2.0-Instruct-v1.0,Llama-3.2-3B-Instruct,Qwen2.5-3B-Instruct
   ```
   Upload it to Drive as `dialect-mh-run/handoff/handoff.tar`.
4. Restart the DGX on its own models only:
   ```bash
   MODELS="Qwen3-0.6B,gemma-3-1b-it,TigerLLM-1B-it,Qwen3.5-0.8B,Qwen3.5-2B" WORKER=1 bash run_all.sh
   ```

When every `results/L4-x-results.tar` is on Drive and the DGX run has finished:

```bash
python setup/sync.py unpack L4-1-results.tar      # once per tar
python setup/sync.py unpack L4-2-results.tar
python setup/sync.py unpack L4-3-results.tar
bash run_all.sh mt_report collect                 # every report and the analysis, over all 14 models
```

Optional, afterwards on the DGX only: `SCALE=1 bash run_all.sh scale` (Qwen3-8B) and `SEEDS="2028 2029" bash run_all.sh seeds`.

## What moves between machines, and why

Each paired comparison (M vs D→M, control→M vs D→M, with and without cue dropout) is trained on **one machine**. That way a difference between systems cannot come from a different GPU.

- The handoff leaves out the DGX's predictions for every system the helper retrains: M, D→M, both cue-dropout variants, and control→M.
- The D and control adapters themselves come from the DGX.
- M-dia and M-both stay as the DGX ran them. The paper notes this.
