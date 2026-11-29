#!/usr/bin/env bash
# Queue the pile-up study: SIM-hit extraction for the points that lack it,
# then the spec, hit proximity and track usage, then the summary tables.
# SKIP_EXTRACT=1 skips extraction (a rerun); DEPENDENCY (e.g.
# afterany:123:456) delays the spec until other chains have finished.
set -euo pipefail
for name in CT_DIR PILEUP_ROOT; do
  [ -n "${!name:-}" ] || { echo "export $name before queueing" >&2; exit 1; }
done
CMP_ROOT="${CMP_ROOT:-/oscar/scratch/$USER/mucoll/count_tracker_cmp}"
STUDY="$CMP_ROOT/norm42_train_10pct"
MEMO_ROOT="$STUDY/memorization_check"
TRACK_TASKS="${TRACK_TASKS:-20}"
mkdir -p "$PILEUP_ROOT/logs"
SPEC_DEPENDENCY=()
[ -z "${DEPENDENCY:-}" ] || SPEC_DEPENDENCY=(--dependency="$DEPENDENCY")

if [ -z "${SKIP_EXTRACT:-}" ]; then
  POINTS="$CMP_ROOT/norm42_v3_high_occupancy/scan_200pct/n3332 $CMP_ROOT/norm42_v3_high_occupancy/scan_400pct/n6664 $STUDY/track_checkpoint_10pct/n0167 $STUDY/occupancy_extension/priority6_one100_one200/n1666"
  EXTRACT=$(sbatch --parsable "${SPEC_DEPENDENCY[@]}" --array=0-3 --mem=128G \
    --export=ALL,CT_DIR="$CT_DIR",MEMO_ROOT="$MEMO_ROOT",POINTS="$POINTS" \
    -o "$PILEUP_ROOT/logs/simhits_%A_%a.out" -e "$PILEUP_ROOT/logs/simhits_%A_%a.err" \
    "$CT_DIR/norm42_train_10pct/submit_extract_occupancy_sim.slurm")
  SPEC_DEPENDENCY=(--dependency="afterok:$EXTRACT")
fi
SPEC=$(sbatch --parsable "${SPEC_DEPENDENCY[@]}" \
  --export=ALL,CT_DIR="$CT_DIR",PILEUP_ROOT="$PILEUP_ROOT",CMP_ROOT="$CMP_ROOT" \
  -o "$PILEUP_ROOT/logs/spec_%j.out" -e "$PILEUP_ROOT/logs/spec_%j.err" \
  "$CT_DIR/norm42_train_10pct/hit_pileup/submit_spec.slurm")
PROXIMITY=$(sbatch --parsable --dependency="afterok:$SPEC" \
  --export=ALL,CT_DIR="$CT_DIR",PILEUP_ROOT="$PILEUP_ROOT" \
  -o "$PILEUP_ROOT/logs/proximity_%A_%a.out" -e "$PILEUP_ROOT/logs/proximity_%A_%a.err" \
  "$CT_DIR/norm42_train_10pct/hit_pileup/submit_proximity.slurm")
TRACKS=$(sbatch --parsable --dependency="afterok:$SPEC" --array="0-$((TRACK_TASKS - 1))" \
  --export=ALL,CT_DIR="$CT_DIR",PILEUP_ROOT="$PILEUP_ROOT",TRACK_TASKS="$TRACK_TASKS" \
  -o "$PILEUP_ROOT/logs/tracks_%A_%a.out" -e "$PILEUP_ROOT/logs/tracks_%A_%a.err" \
  "$CT_DIR/norm42_train_10pct/hit_pileup/submit_tracks.slurm")
SUMMARY=$(sbatch --parsable --dependency="afterok:$PROXIMITY:$TRACKS" \
  --export=ALL,CT_DIR="$CT_DIR",PILEUP_ROOT="$PILEUP_ROOT" \
  -o "$PILEUP_ROOT/logs/summary_%j.out" -e "$PILEUP_ROOT/logs/summary_%j.err" \
  "$CT_DIR/norm42_train_10pct/hit_pileup/submit_summary.slurm")
printf 'extract=%s spec=%s proximity=%s tracks=%s summary=%s\n' \
  "${EXTRACT:-skipped}" "$SPEC" "$PROXIMITY" "$TRACKS" "$SUMMARY"
