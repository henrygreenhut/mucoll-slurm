#!/usr/bin/env bash
set -euo pipefail

for name in CT_DIR DATASETS EXACT_ROOT IMAGE_V2_11 IMAGE BENCHMARK_DIR; do
  [ -n "${!name:-}" ] || { echo "export $name before queueing" >&2; exit 1; }
done
for path in "$DATASETS/dataset_manifest.json" "$IMAGE_V2_11" "$IMAGE" \
            "$BENCHMARK_DIR/setup_config.sh"; do
  [ -e "$path" ] || { echo "missing required path: $path" >&2; exit 1; }
done
[ ! -e "$EXACT_ROOT/prepared" ] || { echo "$EXACT_ROOT/prepared already exists" >&2; exit 1; }
mkdir -p "$EXACT_ROOT/logs"

PREP=$(sbatch --parsable \
  --export=ALL,CT_DIR="$CT_DIR",DATASETS="$DATASETS",EXACT_ROOT="$EXACT_ROOT" \
  -o "$EXACT_ROOT/logs/prepare_%j.out" -e "$EXACT_ROOT/logs/prepare_%j.err" \
  "$CT_DIR/norm42_train_10pct/exact_training_rows/submit_prepare.slurm")
INPUT=$(sbatch --parsable --dependency="afterok:$PREP" \
  --export=ALL,CT_DIR="$CT_DIR",EXACT_ROOT="$EXACT_ROOT",IMAGE_V2_11="$IMAGE_V2_11" \
  -o "$EXACT_ROOT/logs/input_%A_%a.out" -e "$EXACT_ROOT/logs/input_%A_%a.err" \
  "$CT_DIR/norm42_train_10pct/exact_training_rows/submit_input.slurm")
DIGI=$(sbatch --parsable --dependency="afterok:$INPUT" \
  --export=ALL,CT_DIR="$CT_DIR",EXACT_ROOT="$EXACT_ROOT",IMAGE="$IMAGE",BENCHMARK_DIR="$BENCHMARK_DIR" \
  -o "$EXACT_ROOT/logs/digi_%A_%a.out" -e "$EXACT_ROOT/logs/digi_%A_%a.err" \
  "$CT_DIR/norm42_train_10pct/exact_training_rows/submit_digi.slurm")
SPLIT=$(sbatch --parsable --dependency="afterok:$DIGI" \
  --export=ALL,CT_DIR="$CT_DIR",EXACT_ROOT="$EXACT_ROOT",IMAGE="$IMAGE" \
  -o "$EXACT_ROOT/logs/split_%A_%a.out" -e "$EXACT_ROOT/logs/split_%A_%a.err" \
  "$CT_DIR/norm42_train_10pct/exact_training_rows/submit_split.slurm")
RECO=$(sbatch --parsable --dependency="afterok:$SPLIT" \
  --export=ALL,CT_DIR="$CT_DIR",EXACT_ROOT="$EXACT_ROOT",IMAGE="$IMAGE",BENCHMARK_DIR="$BENCHMARK_DIR" \
  -o "$EXACT_ROOT/logs/reco_%A_%a.out" -e "$EXACT_ROOT/logs/reco_%A_%a.err" \
  "$CT_DIR/norm42_train_10pct/exact_training_rows/submit_reco.slurm")
REPORT=$(sbatch --parsable --dependency="afterok:$RECO" \
  --export=ALL,CT_DIR="$CT_DIR",EXACT_ROOT="$EXACT_ROOT" \
  -o "$EXACT_ROOT/logs/report_%j.out" -e "$EXACT_ROOT/logs/report_%j.err" \
  "$CT_DIR/norm42_train_10pct/exact_training_rows/submit_report.slurm")
printf 'prepare=%s input=%s digitization=%s split=%s reconstruction=%s report=%s\n' \
  "$PREP" "$INPUT" "$DIGI" "$SPLIT" "$RECO" "$REPORT"
