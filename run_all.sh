#!/usr/bin/env bash
# Rerun everything from day 1 on the BRAC DGX Spark (Linux, ARM64, NVIDIA GB10). See RERUN.md.
#
#   bash run_all.sh smoke          # ~1 h: one small model end to end. Run this first and look at the outputs
#   bash run_all.sh                # all main stages in order (finished stages are skipped)
#   bash run_all.sh probes swap    # selected stages only
#   SCALE=1 bash run_all.sh scale  # + Qwen3-8B (fits in 128 GB unified memory, full bf16 LoRA)
#   SEEDS="2028 2029" bash run_all.sh seeds   # replicate training seeds on the 3 Stage-0 models
#   MT=1 bash run_all.sh mt        # retrain the Vashantor MT baselines (BanglaT5, TigerLLM); Gemini outputs are reused
#   FORCE=1 bash run_all.sh <stage>  # redo a stage marked done (the scripts underneath still skip finished parts)
#   bash run_all.sh rescore        # NEW CORRECTIONS: replace data/gold/all_dialects.xlsx, then this (no retraining)
#
# No paid API call is made anywhere in this script (Gemini drafts and Gemini MT outputs are reused from data/).
# Every stage is resumable: kill it any time and start again.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(pwd)
[ -f .venv/bin/activate ] && source .venv/bin/activate
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
export DMH_MODELS=${DMH_MODELS:-$HOME/dmh_models}
# 128 GB unified memory: no gradient checkpointing needed (faster, same results). DMH_GRAD_CKPT=on restores it.
export DMH_GRAD_CKPT=${DMH_GRAD_CKPT:-off}
M=$DMH_MODELS
RUN=data/run_all
mkdir -p "$RUN/logs" data/poc/logs reports
GOLD=data/gold/items.jsonl
SWAP=data/poc/mech/swap/items.jsonl

# model folders (in $DMH_MODELS) in the order the Windows run used; short name = after "__"
MAIN=(Qwen__Qwen3-0.6B google__gemma-3-1b-it md-nishat-008__TigerLLM-1B-it Qwen__Qwen3.5-0.8B
      meta-llama__Llama-3.2-1B-Instruct hishab__titulm-llama-3.2-1b-v2.0-Instruct-v1.0
      BanglaLLM__BanglaLLama-3.2-1b-instruct-merged Qwen__Qwen3-1.7B Qwen__Qwen3.5-2B sarvamai__sarvam-1
      google__gemma-2-2b-it Qwen__Qwen2.5-3B-Instruct meta-llama__Llama-3.2-3B-Instruct
      hishab__titulm-llama-3.2-3b-v2.0-Instruct-v1.0)
STAGE0=(Qwen__Qwen3-1.7B google__gemma-2-2b-it meta-llama__Llama-3.2-3B-Instruct)
SCALE_MODELS=(Qwen__Qwen3-8B)
POC_A="zeroshot,vlora,cthenm,dlora,mix,mtrans"          # scored on the gold set too
POC_B="mlora,vthenm,mlora_cd50,vthenm_cd50"             # scored on the gold set and the swap set

short() { echo "${1#*__}"; }
names() { local out=(); for f in "$@"; do out+=("$(short "$f")"); done; (IFS=,; echo "${out[*]}"); }
# Qwen3.5 needs transformers 5.x (.pylibs5); its slow reference kernels need smaller batches.
# Other models: ".pylibs" does not exist on this machine, so the venv's transformers 4.57.1 is used.
pylibs() { case "$1" in *Qwen3.5*) echo ".pylibs5" ;; *) echo ".pylibs" ;; esac; }
maxtok() { case "$1" in *Qwen3.5*) echo 2500 ;; *) echo 8000 ;; esac; }
present() { local out=(); for f in "$@"; do [ -f "$M/$f/config.json" ] && out+=("$f"); done; echo "${out[@]}"; }
align_one() { POC_PYLIBS=$(pylibs "$1") python -m src.mech.align_curve --model "$M/$1" --states base,D,copy; }
probe_one() { POC_PYLIBS=$(pylibs "$1") python -m src.mech.probe --model "$M/$1" --states base,D,copy --max-tokens "$(maxtok "$1")"; }
swap_one() {  # frozen probes on the swap set and on the gold set
  POC_PYLIBS=$(pylibs "$1") python -m src.mech.swap probe --model "$M/$1" --max-tokens "$(maxtok "$1")" &&
  POC_PYLIBS=$(pylibs "$1") python -m src.mech.swap probe --model "$M/$1" --items "$GOLD" --tag gold --max-tokens "$(maxtok "$1")"
}

stage() {  # stage <name> <function>
  local name=$1 fn=$2 mark="$RUN/$1.done"
  if [ -f "$mark" ] && [ "${FORCE:-0}" != 1 ]; then echo "== $name: done before ($(cat "$mark")), skipped"; return 0; fi
  echo "== ${STAGE_TAG:-}$name: start $(date '+%F %T') (log $RUN/logs/$name.log; live bars on this terminal)"
  local t0=$SECONDS
  if "$fn" > >(tee -a "$RUN/logs/$name.log") 2>&1; then
    echo "$(date '+%F %T'), $(( (SECONDS - t0) / 60 )) min" > "$mark"
    echo "== $name: done in $(( (SECONDS - t0) / 60 )) min"
  else
    echo "== $name: FAILED (see $RUN/logs/$name.log). Fix and rerun: bash run_all.sh $name"; exit 1
  fi
}

# ------------------------------------------------------------------ stages
s_check() { python setup/check_env.py; }
s_tests() { python -m pytest -q tests; }
s_data() {  # Part 1 inputs: seeds, gold import (+ text report), swap set
  python -m src.seeds export && python -m src.seeds inspect &&
  python -m src.curation.import_gold &&
  python -m src.mech.swap build
}
s_mt_report() {  # Vashantor MT baselines from the saved outputs (BanglaT5, TigerLLM, Gemini): no training, no API
  python -m src.mt.report --dialect chittagong && python -m src.mt.summary
}
s_models() {
  for w in 1 2 3; do python -m src.poc.download_models --wave $w 2>&1 | tee -a data/poc/logs/download_wave$w.log; done
  local out="$M/BanglaLLM__BanglaLLama-3.2-1b-instruct-merged"
  if [ ! -f "$out/config.json" ]; then
    python -m src.poc.merge_adapter --adapter "$M/BanglaLLM__BanglaLLama-3.2-1b-bangla-alpaca-orca-instruct-v0.0.1" \
      --base "$M/BanglaLLM__BanglaLLama-3.2-1b-unolp-culturax-base-v0.0.1" --out "$out"
  fi
  local miss=(); for f in "${MAIN[@]}"; do [ -f "$M/$f/config.json" ] || miss+=("$f"); done
  if [ ${#miss[@]} -gt 0 ]; then echo "MISSING models: ${miss[*]} (gated ones need HF_TOKEN_POC in .env and an accepted licence)"; return 1; fi
}
s_poc() {  # E1-E4, E9: every fine-tuned system, 5 folds by triplet, on every model; gold + swap sets scored too
  python -m src.poc.run_queue --systems "$POC_A" --extra "$GOLD" --save-adapters --max-wait-h 0.1 &&
  python -m src.poc.run_queue --systems "$POC_B" --extra "$GOLD,$SWAP" --save-adapters --max-wait-h 0.1 &&
  python -m src.poc.mh_report && python -m src.poc.mh_fair
}
s_rescore() {  # NEW CORRECTIONS: re-import the gold workbook and score it with the SAVED fold adapters (no training)
  python -m src.curation.import_gold &&
  python -m src.poc.run_queue --systems "cthenm,dlora,mix,$POC_B" --extra "$GOLD" --rescore --max-wait-h 0.1 || return 1
  if [ "${SCALE:-0}" = 1 ]; then
    python -m src.poc.run_queue --pool scale --systems "cthenm,dlora,mix,$POC_B" --extra "$GOLD" --rescore --max-wait-h 0.1 || return 1
  fi
  for f in $(present "${MAIN[@]}" "${SCALE_MODELS[@]}"); do
    POC_PYLIBS=$(pylibs "$f") python -m src.mech.swap probe --model "$M/$f" --items "$GOLD" --tag gold \
      --max-tokens "$(maxtok "$f")" || return 1
  done
  python -m src.mech.gold_eval
}
s_deadends() {  # E6: layer-restricted LoRA (mupper50 / mlower50) on the Stage-0 models
  python -m src.poc.run_queue --systems mupper50,mlower50 --only "$(names "${STAGE0[@]}")" --max-wait-h 0.1 &&
  python -m src.mech.compare --models "$(names "${STAGE0[@]}")" --systems mlora,mupper50,mlower50
}
s_align() {  # E6 (exploratory): task-free dialect-Standard alignment per layer, states base / D / control
  for f in $(present "${MAIN[@]}"); do align_one "$f" || return 1; done
}
s_probes() {  # E5: layer-wise ridge probes on frozen states (base, D, control), all feature views
  for f in $(present "${MAIN[@]}"); do probe_one "$f" || return 1; done
  python -m src.mech.probe_report && python -m src.mech.probe_ci --models "$(names "${STAGE0[@]}")"
}
s_swap() {  # E7: frozen probes on the swap set; gold check: frozen probes on the gold set
  for f in $(present "${MAIN[@]}"); do swap_one "$f" || return 1; done
}
s_analysis() {  # E7, E8, E9 and the gold check, over every model that has the inputs
  local all; all=$(names $(present "${MAIN[@]}" "${SCALE_MODELS[@]}"))
  python -m src.mech.swap report --models "$all" --readers probe_std,probe_dia,mlora,vthenm,mlora_cd50,vthenm_cd50 &&
  python -m src.mech.cuetype --systems mlora,vthenm,mlora_cd50,vthenm_cd50 &&
  python -m src.mech.cuedrop --models "$all" &&
  python -m src.mech.gold_eval &&
  python -m src.mech.extra.offsets_all > reports/extra_offsets_all.md &&
  python src/mech/extra/swap_pool.py > reports/extra_swap_pool.txt &&
  python src/mech/extra/swap_dm.py > reports/extra_swap_dm.txt &&
  (python src/mech/extra/explore_align.py > reports/extra_align.txt || echo "explore_align skipped") &&
  for f in "${STAGE0[@]}"; do python -m src.mech.extra.control "$M/$f" > "reports/extra_control_$(short "$f").txt" || return 1; done
}
s_scale() {  # SCALE=1: Qwen3-8B through the same pipeline, then the analyses again over all models
  [ "${SCALE:-0}" = 1 ] || { echo "SCALE=1 not set: skipped"; return 0; }
  python -m src.poc.download_models --wave 4 2>&1 | tee -a data/poc/logs/download_wave4.log
  python -m src.poc.run_queue --pool scale --systems "$POC_A" --extra "$GOLD" --save-adapters --max-wait-h 0.1 &&
  python -m src.poc.run_queue --pool scale --systems "$POC_B" --extra "$GOLD,$SWAP" --save-adapters --max-wait-h 0.1 &&
  python -m src.poc.mh_report && python -m src.poc.mh_fair || return 1
  for f in $(present "${SCALE_MODELS[@]}"); do align_one "$f" && probe_one "$f" && swap_one "$f" || return 1; done
  python -m src.mech.probe_report && s_analysis
}
s_seeds() {  # SEEDS="2028 2029": replicate LoRA seeds (same folds) on the Stage-0 models -> reports/seeds/
  [ -n "${SEEDS:-}" ] || { echo "SEEDS not set: skipped"; return 0; }
  mkdir -p reports/seeds
  local s0; s0=$(names "${STAGE0[@]}")
  for s in $SEEDS; do
    local root=data/poc/seeds/s$s
    python -m src.poc.run_queue --only "$s0" --systems "vlora,$POC_B" --extra "$GOLD,$SWAP" --save-adapters \
      --train-seed "$s" --out-root "$root" --max-wait-h 0.1 &&
    python -m src.mech.cuedrop --models "$s0" --mh-root "$root" --out "reports/seeds/mech_cuedrop_s$s.md" &&
    python -m src.mech.cuetype --models "$s0" --systems mlora,vthenm,mlora_cd50,vthenm_cd50 --no-probes \
      --mh-root "$root" --out "reports/seeds/mech_cuetype_s$s.md" &&
    python -m src.mech.gold_eval --models "$s0" --readers mlora,vthenm,mlora_cd50,vthenm_cd50 --mh-root "$root" \
      --out "reports/seeds/gold_eval_s$s.md" || return 1
  done
}
s_mt() {  # MT=1: retrain the Vashantor MT baselines (GPU, no API). Gemini outputs in data/mt/preds are reused.
  [ "${MT:-0}" = 1 ] || { echo "MT=1 not set: skipped"; return 0; }
  for d in chittagong noakhali sylhet barishal mymensingh; do
    for dir in std2dia dia2std; do python -m src.mt.finetune_t5 --model csebuetnlp/banglat5 --direction $dir --dialect $d || return 1; done
  done
  for dir in std2dia dia2std; do
    python -m src.mt.finetune_t5 --model csebuetnlp/banglat5_small --direction $dir --dialect chittagong || return 1
    python -m src.mt.finetune_llm --direction $dir --dialect chittagong || return 1
  done
  s_mt_report
}
s_smoke() {  # one small model end to end; outputs are real (the full run reuses them)
  local f=Qwen__Qwen3-0.6B
  python -m src.poc.download_models --repos Qwen/Qwen3-0.6B 2>&1 | tee -a data/poc/logs/download_wave1.log
  python -m src.poc.run_queue --only Qwen3-0.6B --systems mlora --extra "$GOLD,$SWAP" --save-adapters --max-wait-h 0.1 &&
  python -m src.mech.probe --model "$M/$f" --states base &&
  python -m src.mech.swap probe --model "$M/$f" --items "$GOLD" --tag gold &&
  python -m src.mech.gold_eval --models Qwen3-0.6B --readers mlora,probe_std,probe_dia --out reports/smoke_gold_eval.md &&
  grep -h "fold" data/poc/logs/mh_Qwen3-0.6B.log | tail -5
}

# ------------------------------------------------------------------ order
ALL=(check tests data mt_report models poc deadends align probes swap analysis)
run() { case "$1" in
  check) stage check s_check ;; tests) stage tests s_tests ;; data) stage data s_data ;;
  mt_report) stage mt_report s_mt_report ;; models) stage models s_models ;; poc) stage poc s_poc ;;
  deadends) stage deadends s_deadends ;; align) stage align s_align ;; probes) stage probes s_probes ;;
  swap) stage swap s_swap ;; analysis) FORCE=1 stage analysis s_analysis ;;
  scale) stage scale s_scale ;; seeds) stage seeds s_seeds ;; mt) stage mt s_mt ;;
  rescore) FORCE=1 stage rescore s_rescore ;;
  smoke) stage check s_check && stage tests s_tests && stage data s_data && FORCE=1 stage smoke s_smoke ;;
  *) echo "unknown stage $1 (stages: ${ALL[*]} scale seeds mt smoke rescore)"; exit 2 ;;
esac; }
if [ $# -eq 0 ]; then set -- "${ALL[@]}"; fi
_i=0; for s in "$@"; do _i=$((_i + 1)); STAGE_TAG="[$_i/$#] "; run "$s"; done
echo "== finished $(date '+%F %T')"
