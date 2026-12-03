#!/usr/bin/env bash
# Layer 1 grid of the STAT 546 project on ONE CUDA GPU: sequential and resumable. Every step
# skips outputs that are already finished, so after a crash or time limit just run it again.
#
# Usage, from the repository root:
#   MODEL=Qwen/Qwen2.5-1.5B-Instruct DTYPE=bfloat16 BATCH=8 bash Project/run_layer1.sh [stage ...]
# Stages, in order (default: all): frozen pilot lora sgld eval ts analyze lastlayer
#
# Environment variables (defaults in brackets):
#   PY [python]  MODEL [Qwen/Qwen2.5-1.5B-Instruct]  DTYPE [bfloat16; float16 on pre-Ampere GPUs]
#   DEVICE [cuda]  BATCH [8] training minibatch  EVAL_BATCH [32] scoring batch
#   GC [empty] set GC=--grad-checkpointing on GPUs with little memory
#   SIZES ["256 2048"]  SEEDS ["0 1 2"]  N_MEMBERS [5] ensemble size  DIAG_CHAINS [4] SGLD chains
#     on the diagnostic cell (N=2048, seed 0) for R-hat; chain c warm-starts from member c
#   SIGMA_GRID ["0.01 0.02 0.05 0.1"]  EPS_GRID ["1e-07 1e-06 1e-05"] pilot grids; write sigma0 in plain
#     decimal and eps in Python's %g form, because they appear verbatim in folder names
#   SIGMA0, EPS2048: skip the pilot's choice and use these (EPS2048 is the step size at N=2048;
#     for other N the step is scaled by 2048/N, which keeps eps*N, the step on the mean loss, fixed)
#   SGLD_STEPS [4000] BURN_IN [1000] N_DRAWS [32] PILOT_STEPS [2000] N_CYCLES [4] COLD_T [0.1]
#   CYC_FACTOR [2] cyclical eps0 = CYC_FACTOR * eps, so the average cyclical step equals eps
#
# Rough GPU time for Qwen2.5-1.5B, bf16, ~95-token prompts, batch 8 (estimates from FLOP counts,
# not measurements: A100/H100 vs a ~12 GB consumer card, which is about 4x slower):
#   frozen     1 evaluation pass (~4,500 questions)               ~1 min     | ~4 min
#   pilot      4 LoRA fits + 12 SGLD runs of PILOT_STEPS           ~1 h       | ~4 h
#   lora       |SIZES| x |SEEDS| x N_MEMBERS = 30 fits             ~1 h       | ~4 h
#   sgld       per cell: constant, cyclical, cold + LoRA continuation; plus DIAG_CHAINS-1 chains
#              = 27 runs of SGLD_STEPS steps                       ~3.5 h     | ~14 h
#   eval       ~715 adapter states x ~4,500 questions              ~2.5 h     | ~10 h
#   ts, analyze (CPU)                                              ~10 min
#   lastlayer  feature extraction ~2 min on the GPU, then the CPU study ~1-2 h per size
#              (whitened MALA reference: 4 chains x 12,000 iterations at D = 5 x 1536)
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
DTYPE=${DTYPE:-bfloat16}
DEVICE=${DEVICE:-cuda}
BATCH=${BATCH:-8}
EVAL_BATCH=${EVAL_BATCH:-32}
GC=${GC:-}
SIZES=${SIZES:-"256 2048"}
SEEDS=${SEEDS:-"0 1 2"}
N_MEMBERS=${N_MEMBERS:-5}
DIAG_CHAINS=${DIAG_CHAINS:-4}
SIGMA_GRID=${SIGMA_GRID:-"0.01 0.02 0.05 0.1"}
EPS_GRID=${EPS_GRID:-"1e-07 1e-06 1e-05"}
SGLD_STEPS=${SGLD_STEPS:-4000}
BURN_IN=${BURN_IN:-1000}
N_DRAWS=${N_DRAWS:-32}
PILOT_STEPS=${PILOT_STEPS:-2000}
N_CYCLES=${N_CYCLES:-4}
COLD_T=${COLD_T:-0.1}
CYC_FACTOR=${CYC_FACTOR:-2}

TAG=$(basename "$MODEL")
S=Project/Scripts
R=Project/Results
L=$R/lora/$TAG
G=$R/sgld/$TAG
E=$R/eval/$TAG
DEV=(--dtype "$DTYPE" --device "$DEVICE")
STAGES=${*:-frozen pilot lora sgld eval ts analyze lastlayer}

log() { echo "[$(date '+%H:%M:%S')] $*"; }
fmt() { "$PY" -c "print(f'{float($1):g}')"; }                        # Python %g, as in folder names
eps_for() { "$PY" -c "print(f'{float($1) * 2048 / int($2):g}')"; }     # step size at N = $2
selected() { "$PY" -c "import json; print(json.load(open('$R/pilot/$TAG/selected.json'))['$1'])"; }

choose_settings() {
  if [[ -z "${SIGMA0:-}" || -z "${EPS2048:-}" ]]; then
    [[ -f $R/pilot/$TAG/selected.json ]] || { echo "run the pilot stage first, or set SIGMA0 and EPS2048"; exit 1; }
    SIGMA0=${SIGMA0:-$(selected sigma0)}
    EPS2048=${EPS2048:-$(selected eps)}
  fi
  SIGMA0=$(fmt "$SIGMA0")
  COLD=$(fmt "$COLD_T")
  log "sigma0=$SIGMA0  eps(N=2048)=$EPS2048  cold T=$COLD"
}

train() { "$PY" $S/train_lora.py --model "$MODEL" "${DEV[@]}" --batch-size "$BATCH" --eval-batch-size "$EVAL_BATCH" $GC "$@"; }
sample() { "$PY" $S/sgld_lora.py "${DEV[@]}" --batch-size "$BATCH" --eval-batch-size "$EVAL_BATCH" $GC "$@"; }
evaluate() { "$PY" $S/eval_draws.py "${DEV[@]}" --batch-size "$EVAL_BATCH" "$@"; }

stage_frozen() {
  log "frozen model"
  evaluate --kind frozen --model "$MODEL" --method frozen --cell frozen
}

stage_pilot() {
  log "pilot: sigma0 in {$SIGMA_GRID} x eps in {$EPS_GRID} on N=2048, seed 0"
  for sig in $SIGMA_GRID; do
    sig=$(fmt "$sig")
    train --train-size 2048 --seed 0 --member 0 --sigma0 "$sig"
    for eps in $EPS_GRID; do
      sample --warm-start "$L/n2048_s0_m0_sig$sig" --schedule constant --eps "$eps" --n-steps "$PILOT_STEPS" \
             --burn-in $((PILOT_STEPS / 4)) --n-draws 16 --tag-prefix pilot_
    done
  done
  "$PY" $S/analyze.py --model "$TAG" --select-pilot
}

stage_lora() {
  choose_settings
  for n in $SIZES; do for s in $SEEDS; do for m in $(seq 0 $((N_MEMBERS - 1))); do
    log "LoRA n=$n seed=$s member=$m"
    train --train-size "$n" --seed "$s" --member "$m" --sigma0 "$SIGMA0"
  done; done; done
}

stage_sgld() {
  choose_settings
  for n in $SIZES; do
    eps=$(eps_for "$EPS2048" "$n")
    eps0=$(fmt "$("$PY" -c "print($CYC_FACTOR * $eps)")")
    for s in $SEEDS; do
      W=$L/n${n}_s${s}_m0_sig$SIGMA0
      log "SGLD n=$n seed=$s eps=$eps"
      sample --warm-start "$W" --schedule constant --eps "$eps" --n-steps "$SGLD_STEPS" --burn-in "$BURN_IN" --n-draws "$N_DRAWS"
      sample --warm-start "$W" --schedule cyclical --eps "$eps0" --n-steps "$SGLD_STEPS" --n-cycles "$N_CYCLES" --n-draws "$N_DRAWS"
      sample --warm-start "$W" --schedule constant --eps "$eps" --n-steps "$SGLD_STEPS" --burn-in "$BURN_IN" --n-draws "$N_DRAWS" \
             --temperature "$COLD"
      train --train-size "$n" --seed "$s" --member 0 --sigma0 "$SIGMA0" --continue-from "$W" --continue-steps "$SGLD_STEPS"
    done
  done
  eps=$(eps_for "$EPS2048" 2048)
  for c in $(seq 1 $((DIAG_CHAINS - 1))); do
    log "SGLD diagnostic chain $c (N=2048, seed 0)"
    sample --warm-start "$L/n2048_s0_m${c}_sig$SIGMA0" --chain "$c" --schedule constant --eps "$eps" \
           --n-steps "$SGLD_STEPS" --burn-in "$BURN_IN" --n-draws "$N_DRAWS"
  done
}

stage_eval() {
  choose_settings
  for n in $SIZES; do
    eps=$(eps_for "$EPS2048" "$n")
    eps0=$(fmt "$("$PY" -c "print($CYC_FACTOR * $eps)")")
    for s in $SEEDS; do
      cell=n${n}_s${s}
      W=$L/${cell}_m0_sig$SIGMA0
      members=()
      for m in $(seq 0 $((N_MEMBERS - 1))); do members+=("$L/${cell}_m${m}_sig$SIGMA0"); done
      log "evaluate $cell"
      evaluate --kind adapters --sources "$W" --method lora --cell "$cell"
      evaluate --kind adapters --sources "${members[@]}" --method ensemble --cell "$cell"
      evaluate --kind adapters --sources "${W}_cont$SGLD_STEPS" --method lora_cont --cell "$cell"
      evaluate --kind draws --sources "$G/constant_${cell}_c0_sig${SIGMA0}_eps${eps}_T1" --method sgld --cell "${cell}_c0"
      evaluate --kind draws --sources "$G/cyclical_${cell}_c0_sig${SIGMA0}_eps${eps0}_T1" --method csgld --cell "${cell}_c0"
      evaluate --kind draws --sources "$G/constant_${cell}_c0_sig${SIGMA0}_eps${eps}_T${COLD}" --method sgld_cold --cell "${cell}_c0"
    done
  done
  eps=$(eps_for "$EPS2048" 2048)
  for c in $(seq 1 $((DIAG_CHAINS - 1))); do
    evaluate --kind draws --sources "$G/constant_n2048_s0_c${c}_sig${SIGMA0}_eps${eps}_T1" --method sgld --cell "n2048_s0_c$c"
  done
}

stage_ts() {
  log "temperature scaling"
  shopt -s nullglob
  files=("$E"/lora/*.npz "$E"/ensemble/*.npz "$E"/lora_cont/*.npz "$E"/sgld/*.npz "$E"/csgld/*.npz "$E"/sgld_cold/*.npz)
  shopt -u nullglob
  if (( ${#files[@]} )); then
    "$PY" $S/temperature_scaling.py "${files[@]}"
  fi
}

stage_analyze() {
  log "analysis"
  "$PY" $S/analyze.py --model "$TAG"
}

stage_lastlayer() {
  log "Bayesian last layer"
  "$PY" $S/extract_features.py --model "$MODEL" "${DEV[@]}" --batch-size "$EVAL_BATCH"
  for n in $SIZES; do
    "$PY" $S/last_layer_study.py --features "$R/last_layer/$TAG/features.npz" --train-size "$n" --seed 0
  done
}

for st in $STAGES; do
  "stage_$st"
done
log "done: $STAGES"
