#!/usr/bin/env bash
# run_quick_train_eval.sh -- train quick distillation runs and evaluate them on the human-lineage substitutions,
# one config after another, on a workstation without Slurm (sasselab3, kaessmannserver). See
# DISTILLATION_FINETUNING.md, Section 9.
#
#   cd ~/sds/sd17d003/Anamaria/alphagenome_genomicsxai_code
#   nohup bash slurm/run_quick_train_eval.sh CONFIG [CONFIG ...] > logs/slurm/quick_series_$(date +%Y%m%d_%H%M%S).log 2>&1 &
#
# Per config:
#   1. training (slurm/jobs/finetune_splice.sh; log logs/slurm/ft-<config stem>_<time>.log; resumes)
#   2. archaic_hominin_splicing step 12 (steps_08_finetuned_benchmark.sh) with epoch_02.pth on the quick
#      chromosomes: 08.8 (GPU, resumes per chromosome), 09.1 (Brawand lookup), 08.9 (paired comparison with AG1)
# A config whose training fails is skipped (no evaluation); the next one still runs.
set -uo pipefail

export AG_CLUSTER=${AG_CLUSTER:-sasselab3}
CODE=$(cd "$(dirname "$0")/.." && pwd)
ANA=$(dirname "$CODE")
PKG=$ANA/archaic_hominin_splicing
MODELS=$ANA/alphagenome_genomicsxai/models
CHROMS="1 8 12 15 20 2 4 9 14 19 21"   # as the first quick pair
CKPT=${CKPT:-epoch_02.pth}
CPU_PY=${CPU_PY:-$HOME/miniforge3/envs/archaic_hominin_splicing/bin/python}

for cfg in "$@"; do
    [[ $cfg = /* ]] || cfg=$CODE/$cfg
    stem=$(basename "$cfg" .yaml)
    run=$(grep -E '^run_name:' "$cfg" | awk '{print $2}')
    echo "=== $(date '+%F %T') $stem -> $run"

    log=$CODE/logs/slurm/ft-${stem}_$(date +%Y%m%d_%H%M%S).log
    echo "training; log $log"
    if ! bash "$CODE/slurm/jobs/finetune_splice.sh" "$cfg" --log-every 5 > "$log" 2>&1; then
        echo "training FAILED (see $log); skipping evaluation"; continue
    fi
    if [[ ! -f $MODELS/$run/$CKPT ]]; then
        echo "no $MODELS/$run/$CKPT; skipping evaluation"; continue
    fi

    echo "$(date '+%T') 08.8 (site changes, GPU)"
    ( cd "$PKG" && RUN_DIR=$MODELS/$run CHROMS="$CHROMS" EXTRA_ARGS="--checkpoint-file $CKPT" \
        bash scripts/08.8_submit_locate_predicted_site_changes_finetuned_helix.sbatch ) \
        > "$PKG/logs/gains_$run.log" 2>&1 || { echo "08.8 FAILED (see $PKG/logs/gains_$run.log)"; continue; }
    echo "$(date '+%T') 09.1 + 08.9 (CPU)"
    ( cd "$PKG" && "$CPU_PY" scripts/09.1_predicted_site_changes_in_brawand.py \
          --in-dir tables/11_predicted_site_changes_finetuned/$run \
          --out-dir tables/12_predicted_site_changes_in_brawand_finetuned/$run > logs/09.1_$run.log 2>&1 &&
      "$CPU_PY" scripts/08.9_compare_models_predicted_gains.py --run-dir "$MODELS/$run" > logs/08.9_$run.log 2>&1 ) \
        || { echo "09.1/08.9 FAILED (see $PKG/logs/09.1_$run.log, 08.9_$run.log)"; continue; }
    echo "=== $(date '+%F %T') $run done: $PKG/tables/12_predicted_site_changes_in_brawand_finetuned/comparison/$run"
done
