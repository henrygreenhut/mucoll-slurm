#!/usr/bin/env bash
# Queue a full-corpus-pool replay plan (prepare_replay.py --pool-data-root):
# replay sampling and the downstream chain via queue_replay.sh, then the
# SIM / replay / 10%-model track report against the cached SIM counts.
set -euo pipefail
for name in CT_DIR REPLAY_ROOT CACHED_REPORTS; do
  [ -n "${!name:-}" ] || { echo "export $name before queueing" >&2; exit 1; }
done
test -f "$REPLAY_ROOT/pool/dataset_manifest.json"
OUT=$(DATASETS="$REPLAY_ROOT/pool" REPLAY_MEM="${REPLAY_MEM:-64G}" \
  bash "$CT_DIR/norm42_train_10pct/replay_control/queue_replay.sh")
echo "$OUT"
RECO5=$(sed -n 's/.*reco5=\([0-9]*\).*/\1/p' <<<"$OUT")
RECOU=$(sed -n 's/.*recou=\([0-9]*\).*/\1/p' <<<"$OUT")
REPORT=$(sbatch --parsable --dependency="afterok:$RECO5:$RECOU" \
  --export=ALL,CT_DIR="$CT_DIR",EVAL_ROOT="$REPLAY_ROOT",CACHED_REPORTS="$CACHED_REPORTS",ARM="${ARM:-replay_full}" \
  -o "$REPLAY_ROOT/logs/corpus_report_%j.out" -e "$REPLAY_ROOT/logs/corpus_report_%j.err" \
  "$CT_DIR/norm42_train_10pct/corpus_1pct/submit_report.slurm")
echo "full_pool_report=$REPORT"
