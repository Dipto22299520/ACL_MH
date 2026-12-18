# Running part of the rerun on Colab (for co-authors)

We are splitting the remaining GPU work across four Colab GPUs (the BRAC DGX's finished work is carried over) so it finishes in about a day. Each person runs **one group of models** with one notebook. You do not need to know the code.

## Who does what

The DGX was handed back on 2026-12-18. Its finished work is saved on Drive under `handoff/`, so the remaining work runs on four Colab GPUs.

| group | who | models | Hugging Face |
|---|---|---|---|
| **L4-1** | co-author A | Qwen3-1.7B, BanglaLLama-1B, TituLLM-3B, + probes only: Qwen3-0.6B, TigerLLM-1B | no login needed |
| **L4-2** | co-author B | gemma-2-2b-it, sarvam-1, Llama-3.2-1B, + probes only: gemma-3-1b-it | Gemma + Llama licences |
| **L4-3** | co-author C | Llama-3.2-3B, Qwen2.5-3B, TituLLM-1B | Llama licence |
| **L4-4** | whoever finishes first (an A100 also works) | Qwen3.5-0.8B, Qwen3.5-2B | no login needed |

A group must be run by **one person only**. Two sessions on the same group would overwrite each other's files on Drive.

Rough cost per group: **10–20 hours of L4 time, about 50–100 Colab compute units.** L4-4 is the least certain, because Qwen3.5 runs on slower kernels. Colab Pro gives 100 units a month, so give the heaviest groups (L4-3, L4-4) to the account with the most units.

## One-time setup (15 minutes; do it today)

1. **Drive folder.** The owner shares the Drive folder `dialect-mh-run` with you by email, as Editor. Never use "anyone with the link": it contains the clinician data.
   - Open it in Drive, then **Organize → Add shortcut → My Drive**. The notebook looks for `MyDrive/dialect-mh-run`.
   - The folder contains `dialect-mh-<date>.zip`, `colab_run.ipynb`, `COLAB.md`, `handoff/`, and `results/`.
2. **Colab.** You need Colab Pro or bought compute units; the free tier has no L4.
3. **Hugging Face (L4-2 and L4-3 only).** Licence requests for Llama can take hours to be approved, so do this first.
   - Log in at huggingface.co and accept the licence on each model page your group needs:
     - L4-2: `google/gemma-2-2b-it`, `google/gemma-3-1b-it` and `meta-llama/Llama-3.2-1B-Instruct`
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

Tell the owner it is done.

**If a cell fails**, copy the last ~30 lines of its output and send them to the owner. Do not edit the code. Running again is always safe.

**Your first fold time** appears about 10–15 minutes into cell 6, as a line with `fold 0`. Send it to the owner: it sets the real time estimate.

## Drive space

Each group writes about 5–15 GB to Drive. Most of that is the fold adapters, which let us score new dialect corrections later without retraining. The files count against the Drive quota of the person who runs the group.

If you are short of space, untick `KEEP_FOLD_ADAPTERS` in cell 1 before starting. **Leave `KEEP_BASE_FEATS` on:** the DGX analysis needs those files.

## DGX handover (done once, 2026-12-18)

Run these on the DGX after stopping `run_all.sh` with Ctrl-C. No new code is needed there.

```bash
cd ~/dialect-mh                              # the repo folder (inside the container: /work)
M=${DMH_MODELS:-$HOME/dmh_models}            # the model folder (inside the container: /models)
ls "$M/_adapters"                            # must list the model names; if empty, M is wrong
# 1) all results + D/control adapters (small, a few GB): upload this FIRST
tar cf ~/dgx-results.tar --transform 's,^,repo/,' data/poc reports data/run_all
( cd "$M" && tar rf ~/dgx-results.tar --exclude='_adapters/*/folds' \
    --transform 's,^_adapters,adapters,;s,^_feats,feats,' _adapters $( [ -d _feats ] && echo _feats ) )
# 2) fold adapters (large): only for scoring new corrections later without retraining
( cd "$M" && tar cf ~/dgx-folds.tar --transform 's,^_adapters,adapters,' _adapters/*/folds )
ls -lh ~/dgx-*.tar
tar tf ~/dgx-results.tar | cut -d/ -f1-5 | sort -u | head -40   # check: repo/data/poc/mh/<model> and adapters/<model>
```

Upload `dgx-results.tar` to Drive as `dialect-mh-run/handoff/dgx-results.tar`, then `dgx-folds.tar` to the same folder. If you have a USB disk, also copy both files to it.

**Only after the upload has finished and its size on Drive matches `ls -lh`,** wipe our data and token from the DGX before returning it. It holds the clinician data, and possibly a Hugging Face token in `.env` or `~/.cache/huggingface`:

```bash
rm -rf ~/dialect-mh ~/dmh_models ~/dgx-*.tar ~/.cache/huggingface    # plus /work and /models if you used the container
```

Then revoke that Hugging Face token at huggingface.co → Settings → Access Tokens.

## At the end: putting it together

When every `results/L4-x-results.tar` is on Drive, the owner assembles everything on one machine, in a fresh copy of the project with empty model/adapter folders, and runs:

```bash
python setup/sync.py unpack dgx-results.tar
python setup/sync.py unpack dgx-folds.tar          # optional
python setup/sync.py unpack L4-1-results.tar       # once per group, after the DGX files
python setup/sync.py unpack L4-2-results.tar
python setup/sync.py unpack L4-3-results.tar
python setup/sync.py unpack L4-4-results.tar
bash run_all.sh mt_report collect                  # every report and the analysis, over all 14 models
```

Qwen3-8B and the replicate seeds were planned for the DGX. Without it they need Colab units (an A100 for Qwen3-8B), so they run only if units remain.

## What moves between machines, and why

Each paired comparison (M vs D→M, control→M vs D→M, with and without cue dropout) is trained on **one machine**. That way a difference between systems cannot come from a different GPU.

- A model whose pass B (M, D→M, both cue-dropout variants) finished on the DGX keeps all its DGX results. Colab only adds its probe stages.
- For a model whose pass B was not finished there, the notebook drops the DGX's M, D→M, cue-dropout and control→M results and retrains all of them on Colab.
- The D and control adapters themselves come from the DGX.
- M-dia and M-both stay as the DGX ran them. The paper notes this.
