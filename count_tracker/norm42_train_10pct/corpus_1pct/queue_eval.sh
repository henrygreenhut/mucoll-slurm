#!/usr/bin/env bash
# Queue COUNT sampling with a corpus-size model on a prepare_eval.py plan, the
# unchanged reuse downstream chain, and replay_report.py against the cached
# SIM and 10%-model counts.  One sampling shard per event (SHARDS_PER_POINT).
set -euo pipefail

for name in CT_DIR EVAL_ROOT MODEL_ROOT PAPER1_ROOT CACHED_REPORTS GENBIB_DIR GEOMAP \
            IMAGE_V2_11 IMAGE BENCHMARK_DIR; do
  [ -n "${!name:-}" ] || { echo "export $name before queueing" >&2; exit 1; }
done
PLAN="$EVAL_ROOT/plan.json"; test -f "$PLAN"; mkdir -p "$EVAL_ROOT/logs"
HELPER="$CT_DIR/norm42_train_10pct/occupancy_extension/plan_task.py"
POINTS=$(python3 "$HELPER" --plan "$PLAN" --stage point --index 0 --count)
SHARDS="${SHARDS_PER_POINT:-5}"
DEPENDENCY_ARGS=()
[ -z "${AFTEROK:-}" ] || DEPENDENCY_ARGS=(--dependency="afterok:$AFTEROK")

SAMPLE=$(sbatch --parsable "${DEPENDENCY_ARGS[@]}" \
  --array="0-$((POINTS * SHARDS - 1))%${SAMPLE_CONCURRENCY:-6}" \
  --time="${SAMPLE_TIME:-08:00:00}" \
  --export=ALL,CT_DIR="$CT_DIR",EXT_ROOT="$EVAL_ROOT",MODEL_10PCT="$MODEL_ROOT",PAPER1_ROOT="$PAPER1_ROOT",SHARDS_PER_POINT="$SHARDS",SEED_BASE="${SEED_BASE:-12345}",MAX_ROUNDS="${MAX_ROUNDS:-100}" \
  -o "$EVAL_ROOT/logs/sample_%A_%a.out" -e "$EVAL_ROOT/logs/sample_%A_%a.err" \
  "$CT_DIR/norm42_train_10pct/occupancy_extension/submit_sampling.slurm")

DOWNSTREAM=$(AFTEROK="$SAMPLE" EXT_ROOT="$EVAL_ROOT" \
  bash "$CT_DIR/norm42_train_10pct/occupancy_extension/queue_reuse_downstream.sh")
RECO5=$(sed -n 's/.*reco5=\([0-9]*\).*/\1/p' <<<"$DOWNSTREAM")
RECOU=$(sed -n 's/.*recou=\([0-9]*\).*/\1/p' <<<"$DOWNSTREAM")

REPORT=$(sbatch --parsable --dependency="afterok:$RECO5:$RECOU" \
  --export=ALL,CT_DIR="$CT_DIR",EVAL_ROOT="$EVAL_ROOT",CACHED_REPORTS="$CACHED_REPORTS",ARM="${ARM:-count_1pct}" \
  -o "$EVAL_ROOT/logs/corpus_report_%j.out" -e "$EVAL_ROOT/logs/corpus_report_%j.err" \
  "$CT_DIR/norm42_train_10pct/corpus_1pct/submit_report.slurm")
printf 'sampling=%s %s corpus_report=%s\n' "$SAMPLE" "$DOWNSTREAM" "$REPORT"
