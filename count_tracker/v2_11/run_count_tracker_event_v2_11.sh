#!/bin/bash
# One-event SIM/COUNT comparison using the v2.11 digitization and CKF path.
set -euo pipefail

IMAGE_V2_11="${IMAGE_V2_11:-/oscar/data/mleblan6/mucoll/mucoll-sim-ubuntu24_v2.11-amd64.sif}"
GENBIB_DIR="${GENBIB_DIR:-}"
CT_DIR="${CT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
V2_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASSIGN_PYTHON="${ASSIGN_PYTHON:-python3}"
CELLID_CHUNK_SIZE="${CELLID_CHUNK_SIZE:-200000}"
# Largest fraction of COUNT hits CellID assignment may drop.
COUNT_TOLERANCE="${COUNT_TOLERANCE:-0.05}"

CONDITIONS=""; CONSTRUCTION=""; SPLIT=""; EVENT_ID=""
COUNT_SAMPLES=""; GEOMAP=""; ONLY=""; OUTPUT=""; STOP_AFTER=""

while [ $# -gt 0 ]; do
    case "$1" in
        --conditions) CONDITIONS="$2"; shift 2 ;;
        --construction) CONSTRUCTION="$2"; shift 2 ;;
        --split) SPLIT="$2"; shift 2 ;;
        --event-id) EVENT_ID="$2"; shift 2 ;;
        --count-samples) COUNT_SAMPLES="$2"; shift 2 ;;
        --geomap) GEOMAP="$2"; shift 2 ;;
        --only) ONLY="$2"; shift 2 ;;
        --stop-after) STOP_AFTER="$2"; shift 2 ;;
        --output) OUTPUT="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

for name in GENBIB_DIR CONDITIONS CONSTRUCTION SPLIT EVENT_ID OUTPUT; do
    [ -n "${!name}" ] || { echo "Missing required argument/environment: $name" >&2; exit 1; }
done
for path in "$IMAGE_V2_11" "$GENBIB_DIR/reco/assign_actual_cellid.py" \
            "$V2_DIR/extract_sim_hits_v2_11.py" \
            "$V2_DIR/assign_actual_cellid_chunked.py" \
            "$V2_DIR/write_bib_only_input_v2_11.py" "$V2_DIR/run_reco_v2_11.sh"; do
    [ -e "$path" ] || { echo "Missing required path: $path" >&2; exit 1; }
done

DO_SIM=1; DO_COUNT=1
case "$ONLY" in
    SIM) DO_COUNT=0 ;;
    COUNT) DO_SIM=0 ;;
    "") : ;;
    *) echo "--only must be SIM or COUNT" >&2; exit 1 ;;
esac
case "$STOP_AFTER" in
    input|"") : ;;
    *) echo "--stop-after currently supports only input" >&2; exit 1 ;;
esac

if [ "$DO_COUNT" -eq 1 ]; then
    [ -n "$COUNT_SAMPLES" ] || { echo "COUNT needs --count-samples" >&2; exit 1; }
    COUNT_EVENT_DIR="$COUNT_SAMPLES/$SPLIT/$EVENT_ID"
    [ -d "$COUNT_EVENT_DIR" ] || { echo "Missing COUNT samples: $COUNT_EVENT_DIR" >&2; exit 1; }
fi
if [ "$DO_SIM" -eq 1 ] || [ "$DO_COUNT" -eq 1 ]; then
    [ -n "$GEOMAP" ] || { echo "SIM/COUNT geometry assignment needs --geomap" >&2; exit 1; }
    if [ ! -f "$GEOMAP" ]; then
        IMAGE_V2_11="$IMAGE_V2_11" bash "$V2_DIR/build_geomap_v2_11.sh" "$GEOMAP"
    fi
    "$ASSIGN_PYTHON" -c 'import numpy, scipy' >/dev/null 2>&1 || {
        echo "ASSIGN_PYTHON must provide NumPy and SciPy (use the genbib Python)" >&2
        exit 1
    }
fi
[ -n "${EXTRACT_PYTHON:-}" ] || { echo "EXTRACT_PYTHON is required" >&2; exit 1; }
"$EXTRACT_PYTHON" -c 'import numpy, uproot, awkward' >/dev/null 2>&1 || {
    echo "EXTRACT_PYTHON must provide NumPy, uproot, and awkward" >&2
    exit 1
}

mkdir -p "$OUTPUT"
OUTPUT="$(cd "$OUTPUT" && pwd)"
echo "=== v2.11 event $CONSTRUCTION/$SPLIT/$EVENT_ID (SIM=$DO_SIM COUNT=$DO_COUNT) ==="

if [ "$DO_SIM" -eq 1 ]; then
    echo "--- extract SIM BIB numerically (no podio) ---"
    "$EXTRACT_PYTHON" "$V2_DIR/extract_sim_hits_v2_11.py" \
        --conditions "$CONDITIONS" --construction "$CONSTRUCTION" \
        --split "$SPLIT" --event-id "$EVENT_ID" \
        --output "$OUTPUT/SIM/extracted"

    echo "--- assign v2.11 CellIDs (SIM) ---"
    "$ASSIGN_PYTHON" "$V2_DIR/assign_actual_cellid_chunked.py" \
        --native-script "$GENBIB_DIR/reco/assign_actual_cellid.py" \
        --input-dir "$OUTPUT/SIM/extracted" \
        --output-dir "$OUTPUT/SIM/assigned" \
        --input-format 10col \
        --chunk-size "$CELLID_CHUNK_SIZE" \
        --geomap-path "$GEOMAP"
fi

# CellID assignment is geometry dependent but not software-stack dependent once
# the v2.11 map exists.  Run it with genbib because the v2.11 image lacks
# SciPy; no v3 geometry or reconstruction code is used here.
if [ "$DO_COUNT" -eq 1 ]; then
    echo "--- assign v2.11 CellIDs (COUNT) ---"
    "$ASSIGN_PYTHON" "$V2_DIR/assign_actual_cellid_chunked.py" \
        --native-script "$GENBIB_DIR/reco/assign_actual_cellid.py" \
        --input-dir "$COUNT_EVENT_DIR" \
        --output-dir "$OUTPUT/COUNT/assigned" \
        --input-format 9col \
        --chunk-size "$CELLID_CHUNK_SIZE" \
        --geomap-path "$GEOMAP"
fi

# Write BIB-only paired input records with the v2.11 podio/EDM4hep runtime.
export CTS_CT_DIR="$CT_DIR" CTS_CONDITIONS="$CONDITIONS"
export CTS_CONSTRUCTION="$CONSTRUCTION" CTS_SPLIT="$SPLIT" CTS_EVENT_ID="$EVENT_ID"
export CTS_V2_DIR="$V2_DIR" CTS_OUTPUT="$OUTPUT"
export CTS_DO_SIM="$DO_SIM" CTS_DO_COUNT="$DO_COUNT" CTS_COUNT_TOLERANCE="$COUNT_TOLERANCE"

apptainer exec --pwd "$CT_DIR" --bind /oscar:/oscar,"$CT_DIR:$CT_DIR:ro" "$IMAGE_V2_11" bash -lc '
    set -eo pipefail
    source /opt/setup_mucoll.sh
    set -u
    if [ "$CTS_DO_COUNT" -eq 1 ]; then
        python3 "$CTS_V2_DIR/write_bib_only_input_v2_11.py" \
            --conditions "$CTS_CONDITIONS" --construction "$CTS_CONSTRUCTION" \
            --split "$CTS_SPLIT" --event-id "$CTS_EVENT_ID" \
            --sample COUNT --arrays "$CTS_OUTPUT/COUNT/assigned" \
            --count-tolerance "$CTS_COUNT_TOLERANCE" \
            --output "$CTS_OUTPUT/COUNT/input"
    fi
    if [ "$CTS_DO_SIM" -eq 1 ]; then
        python3 "$CTS_V2_DIR/write_bib_only_input_v2_11.py" \
            --conditions "$CTS_CONDITIONS" --construction "$CTS_CONSTRUCTION" \
            --split "$CTS_SPLIT" --event-id "$CTS_EVENT_ID" \
            --sample SIM --arrays "$CTS_OUTPUT/SIM/assigned" \
            --output "$CTS_OUTPUT/SIM/input"
    fi
'

if [ "$STOP_AFTER" = input ]; then
    echo "=== v2.11 inputs prepared: $OUTPUT ==="
    exit 0
fi

run_one_reco() {
    local sample="$1"
    echo "--- v2.11 reconstruct $sample ---"
    IMAGE_V2_11="$IMAGE_V2_11" NUM_EVENTS=1 \
        INPUT_FILE="$OUTPUT/$sample/input/input.edm4hep.root" \
        OUTPUT_DIR="$OUTPUT/$sample/reco" \
        bash "$V2_DIR/run_reco_v2_11.sh"
}
[ "$DO_SIM" -eq 1 ] && run_one_reco SIM
[ "$DO_COUNT" -eq 1 ] && run_one_reco COUNT

echo "=== v2.11 done: $OUTPUT ==="
