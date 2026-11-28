#!/usr/bin/env bash
# SIM vs 10%-model vs corpus-size-model track counts on a prepare_eval.py plan.
#SBATCH --job-name=count1_report
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
: "${CT_DIR:?}"; : "${EVAL_ROOT:?}"; : "${CACHED_REPORTS:?space-separated report.json paths}"
module load miniforge3/25.3.0-3-a6hh
eval "$(conda shell.bash hook)"
conda activate count-hdf
CACHED=()
for report in $CACHED_REPORTS; do CACHED+=(--cached-report "$report"); done
python "$CT_DIR/norm42_train_10pct/replay_control/replay_report.py" \
  --root "$EVAL_ROOT" "${CACHED[@]}" --arm "${ARM:-count_1pct}" \
  --output "$EVAL_ROOT/corpus_report.json" --csv "$EVAL_ROOT/corpus_report.csv"
