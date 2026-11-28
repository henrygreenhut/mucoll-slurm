#!/bin/bash
#SBATCH --job-name=count10_exact_input
#SBATCH --partition=batch
#SBATCH --array=0-1%2
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=12:00:00
set -euo pipefail

: "${CT_DIR:?}"; : "${EXACT_ROOT:?}"; : "${IMAGE_V2_11:?}"
EVENTS=(train_only train_plus_val)
EVENT="${EVENTS[${SLURM_ARRAY_TASK_ID:?}]}"
OUTPUT="$EXACT_ROOT/inputs/$EVENT"
if [ -f "$OUTPUT/input.edm4hep.root" ]; then echo "$EVENT input exists"; exit 0; fi
[ ! -e "$OUTPUT" ] || { echo "refusing incomplete output $OUTPUT" >&2; exit 1; }
mkdir -p "$(dirname "$OUTPUT")"

export CTS_CT_DIR="$CT_DIR" CTS_EXACT_ROOT="$EXACT_ROOT" CTS_EVENT="$EVENT" CTS_OUTPUT="$OUTPUT"
apptainer exec --pwd "$CT_DIR" --bind /oscar:/oscar,"$CT_DIR:$CT_DIR:ro" \
  "$IMAGE_V2_11" bash -lc '
    set -eo pipefail
    source /opt/setup_mucoll.sh
    set -u
    python3 "$CTS_CT_DIR/norm42_train_10pct/exact_training_rows/write_input.py" \
      --prepared "$CTS_EXACT_ROOT/prepared" --event "$CTS_EVENT" --output "$CTS_OUTPUT"
  '
