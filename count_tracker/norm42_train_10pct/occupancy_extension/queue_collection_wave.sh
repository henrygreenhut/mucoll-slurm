#!/usr/bin/env bash
# Queue a one-point, one-event reuse plan whose COUNT sampling is split across
# collection groups: conditions -> per-group sampling -> input through report.
set -euo pipefail

for name in CT_DIR EXT_ROOT POINT_TAG COLLECTION_GROUPS MODEL_10PCT PAPER1_ROOT \
            GENBIB_DIR GEOMAP IMAGE_V2_11 IMAGE BENCHMARK_DIR; do
  [ -n "${!name:-}" ] || { echo "export $name before queueing" >&2; exit 1; }
done
PLAN="$EXT_ROOT/plan.json"; test -f "$PLAN"; mkdir -p "$EXT_ROOT/logs"
HELPER="$CT_DIR/norm42_train_10pct/occupancy_extension/plan_task.py"
POINTS=$(python3 "$HELPER" --plan "$PLAN" --stage point --index 0 --count)
EVENTS=$(python3 "$HELPER" --plan "$PLAN" --stage event --index 0 --count)
[ "$POINTS" -eq 1 ] && [ "$EVENTS" -eq 1 ] || {
  echo "collection waves expect one point with one event" >&2; exit 2;
}
IFS=';' read -r -a GROUPS_ARRAY <<<"$COLLECTION_GROUPS"
python3 - "${GROUPS_ARRAY[@]}" <<'PY'
import sys
expected = {"VBC", "VEC", "ITBC", "ITEC", "OTBC", "OTEC"}
seen = [name for group in sys.argv[1:] for name in group.split()]
if len(seen) != len(set(seen)) or set(seen) != expected:
    sys.exit(f"COLLECTION_GROUPS must cover each collection once: {seen}")
PY
DEPENDENCY_ARGS=()
[ -z "${AFTEROK:-}" ] || DEPENDENCY_ARGS=(--dependency="afterok:$AFTEROK")

CONDITIONS=$(sbatch --parsable "${DEPENDENCY_ARGS[@]}" --array=0-0 \
  --mem="${CONDITION_MEM:-64G}" --time="${CONDITION_TIME:-2-00:00:00}" \
  --export=ALL,CT_DIR="$CT_DIR",EXT_ROOT="$EXT_ROOT" \
  -o "$EXT_ROOT/logs/conditions_%A_%a.out" -e "$EXT_ROOT/logs/conditions_%A_%a.err" \
  "$CT_DIR/norm42_train_10pct/occupancy_extension/submit_conditions.slurm")

SAMPLE=$(sbatch --parsable --dependency="afterok:$CONDITIONS" \
  --array="0-$((${#GROUPS_ARRAY[@]} - 1))%${SAMPLE_CONCURRENCY:-2}" \
  --export=ALL,CT_DIR="$CT_DIR",EXT_ROOT="$EXT_ROOT",POINT_TAG="$POINT_TAG",COLLECTION_GROUPS="$COLLECTION_GROUPS",MODEL_10PCT="$MODEL_10PCT",PAPER1_ROOT="$PAPER1_ROOT",SEED_BASE="${SEED_BASE:-12345}",MAX_ROUNDS="${MAX_ROUNDS:-100}" \
  -o "$EXT_ROOT/logs/colsample_%A_%a.out" -e "$EXT_ROOT/logs/colsample_%A_%a.err" \
  "$CT_DIR/norm42_train_10pct/occupancy_extension/submit_collection_sampling.slurm")

DOWNSTREAM=$(AFTEROK="$SAMPLE" \
  bash "$CT_DIR/norm42_train_10pct/occupancy_extension/queue_reuse_downstream.sh")
printf 'conditions=%s sampling=%s %s\n' "$CONDITIONS" "$SAMPLE" "$DOWNSTREAM"
