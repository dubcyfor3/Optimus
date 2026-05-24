#!/bin/bash
# Optimus offline throughput evaluation — runs one or more datasets in sequence.
#
# Usage:
#   bash scripts/run_offline_eval.sh <model> [dataset...] [options]
#
# Arguments:
#   model      Model path or HuggingFace repo ID (required).
#   dataset    One or more dataset names: gsm8k humaneval ifeval mbpp sharegpt.
#              Defaults to "gsm8k humaneval ifeval mbpp" when not specified.
#
# Options (flags or env vars):
#   --concurrency N        Max batch size.          Env: CONCURRENCY    Default: 256
#   --chunk-size N         Chunked decode size.     Env: CHUNK_SIZE     Default: 32
#   --extended-window      Enable extended window.  Env: EXTENDED_WINDOW=1
#   --output-dir DIR       Result directory.        Env: OUTPUT_DIR     Default: results/offline
#
# Examples:
#   # SDAR on GSM8K and HumanEval, concurrency 128
#   bash scripts/run_offline_eval.sh JetLM/SDAR-8B-Chat-b32 gsm8k humaneval --concurrency 128
#
#   # LLaDA 2.0 on all datasets with extended window enabled
#   bash scripts/run_offline_eval.sh inclusionAI/LLaDA2.0-mini --extended-window
#
#   # Sweep chunk sizes over GSM8K
#   for SIZE in 32 16 8; do
#       bash scripts/run_offline_eval.sh JetLM/SDAR-8B-Chat-b32 gsm8k --chunk-size $SIZE
#   done

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------------------
# Parse positional and flag arguments
# ---------------------------------------------------------------------------
if [[ $# -lt 1 ]]; then
    echo "Usage: bash scripts/run_offline_eval.sh <model> [dataset...] [--concurrency N] [--chunk-size N] [--extended-window] [--output-dir DIR]" >&2
    exit 1
fi

MODEL="$1"; shift

DATASETS=()
CONCURRENCY="${CONCURRENCY:-256}"
CHUNK_SIZE="${CHUNK_SIZE:-32}"
EXTENDED_WINDOW="${EXTENDED_WINDOW:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-results/offline}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        gsm8k|humaneval|ifeval|mbpp|sharegpt)
            DATASETS+=("$1"); shift ;;
        --concurrency)
            CONCURRENCY="$2"; shift 2 ;;
        --chunk-size)
            CHUNK_SIZE="$2"; shift 2 ;;
        --extended-window)
            EXTENDED_WINDOW=1; shift ;;
        --output-dir)
            OUTPUT_DIR="$2"; shift 2 ;;
        *)
            echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

# Default dataset set when none specified.
if [[ ${#DATASETS[@]} -eq 0 ]]; then
    DATASETS=(gsm8k humaneval ifeval mbpp)
fi

EXTENDED_WINDOW_FLAG=""
if [[ "${EXTENDED_WINDOW}" == "1" ]]; then
    EXTENDED_WINDOW_FLAG="--extended-window"
fi

# ---------------------------------------------------------------------------
# Print run configuration
# ---------------------------------------------------------------------------
echo "========================================="
echo "Optimus offline evaluation"
echo "  Model        : ${MODEL}"
echo "  Datasets     : ${DATASETS[*]}"
echo "  Concurrency  : ${CONCURRENCY}"
echo "  Chunk size   : ${CHUNK_SIZE}"
echo "  Ext window   : $([ "${EXTENDED_WINDOW}" == "1" ] && echo "enabled (32)" || echo "disabled")"
echo "  Output dir   : ${OUTPUT_DIR}"
echo "========================================="

# ---------------------------------------------------------------------------
# Run each dataset
# ---------------------------------------------------------------------------
for DATASET in "${DATASETS[@]}"; do
    echo ""
    echo "--- Dataset: ${DATASET} ---"
    python "${SCRIPT_DIR}/run_offline_eval.py" \
        "${MODEL}" "${DATASET}" \
        --concurrency "${CONCURRENCY}" \
        --chunk-size "${CHUNK_SIZE}" \
        --output-dir "${OUTPUT_DIR}" \
        ${EXTENDED_WINDOW_FLAG}
done

echo ""
echo "Done. Results written to: ${OUTPUT_DIR}"
