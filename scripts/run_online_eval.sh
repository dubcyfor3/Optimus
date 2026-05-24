#!/bin/bash
# Optimus online serving evaluation — runs one traffic configuration.
#
# Usage:
#   bash scripts/run_online_eval.sh <model> [options]
#
# Arguments:
#   model      Model path or HuggingFace repo ID (required).
#
# Options (flags or env vars):
#   --request-rate R         Open-loop arrival rate (req/s).  Env: REQUEST_RATE    Default: 4
#   --concurrency N          Closed-loop fixed concurrency.   Env: CONCURRENCY     (overrides rate)
#   --chunk-size N           Chunked-decode chunk size.       Env: CHUNK_SIZE      Default: 32
#   --extended-window        Enable extended decoding window. Env: EXTENDED_WINDOW=1
#   --no-scheduler           Disable elastic scheduler.       Env: USE_SCHEDULER=0
#   --target-completed N     Stop after N completed requests. Env: TARGET_COMPLETED Default: 256
#   --max-in-flight N        Max in-flight (open-loop).       Env: MAX_IN_FLIGHT   Default: 512
#   --max-batch-size N       Engine max batch size.           Env: MAX_BATCH_SIZE  Default: 256
#   --dataset PATH           Dataset path or HF ID.           Env: DATASET         Default: ShareGPT
#   --num-prompts N          Prompts to sample.               Env: NUM_PROMPTS     Default: 2000
#   --output-dir DIR         Result directory.                Env: OUTPUT_DIR      Default: results/online
#   --output-file FILE       CSV output path.                 Env: OUTPUT_FILE
#
# Examples:
#   # Open-loop, 4 req/s with elastic scheduler (default)
#   bash scripts/run_online_eval.sh JetLM/SDAR-8B-Chat-b32 --request-rate 4
#
#   # Open-loop without elastic scheduler
#   bash scripts/run_online_eval.sh JetLM/SDAR-8B-Chat-b32 --request-rate 4 --no-scheduler
#
#   # Closed-loop, 64 concurrent requests
#   bash scripts/run_online_eval.sh JetLM/SDAR-8B-Chat-b32 --concurrency 64
#
#   # Sweep request rates
#   for RATE in 2 4 8 16; do
#       bash scripts/run_online_eval.sh JetLM/SDAR-8B-Chat-b32 --request-rate $RATE
#   done

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------------------
# Parse positional and flag arguments
# ---------------------------------------------------------------------------
if [[ $# -lt 1 ]]; then
    echo "Usage: bash scripts/run_online_eval.sh <model> [options]" >&2
    exit 1
fi

MODEL="$1"; shift

REQUEST_RATE="${REQUEST_RATE:-4}"
CONCURRENCY="${CONCURRENCY:-}"
CHUNK_SIZE="${CHUNK_SIZE:-32}"
EXTENDED_WINDOW="${EXTENDED_WINDOW:-0}"
USE_SCHEDULER="${USE_SCHEDULER:-1}"
TARGET_COMPLETED="${TARGET_COMPLETED:-256}"
MAX_IN_FLIGHT="${MAX_IN_FLIGHT:-512}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-256}"
DATASET="${DATASET:-anon8231489123/ShareGPT_Vicuna_unfiltered}"
NUM_PROMPTS="${NUM_PROMPTS:-2000}"
OUTPUT_DIR="${OUTPUT_DIR:-results/online}"
OUTPUT_FILE="${OUTPUT_FILE:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --request-rate)    REQUEST_RATE="$2";    shift 2 ;;
        --concurrency)     CONCURRENCY="$2";     shift 2 ;;
        --chunk-size)      CHUNK_SIZE="$2";      shift 2 ;;
        --extended-window) EXTENDED_WINDOW=1;    shift ;;
        --use-scheduler)   USE_SCHEDULER=1;      shift ;;
        --no-scheduler)    USE_SCHEDULER=0;      shift ;;
        --target-completed) TARGET_COMPLETED="$2"; shift 2 ;;
        --max-in-flight)   MAX_IN_FLIGHT="$2";   shift 2 ;;
        --max-batch-size)  MAX_BATCH_SIZE="$2";  shift 2 ;;
        --dataset)         DATASET="$2";         shift 2 ;;
        --num-prompts)     NUM_PROMPTS="$2";     shift 2 ;;
        --output-dir)      OUTPUT_DIR="$2";      shift 2 ;;
        --output-file)     OUTPUT_FILE="$2";     shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

mkdir -p "${OUTPUT_DIR}"

# ---------------------------------------------------------------------------
# Print run configuration
# ---------------------------------------------------------------------------
echo "========================================="
echo "Optimus online serving evaluation"
echo "  Model           : ${MODEL}"
echo "  Dataset         : ${DATASET}"
if [ -n "${CONCURRENCY}" ]; then
    echo "  Traffic         : closed-loop (concurrency=${CONCURRENCY})"
else
    echo "  Traffic         : open-loop (rate=${REQUEST_RATE} req/s)"
fi
echo "  Chunk size      : ${CHUNK_SIZE}"
echo "  Extended window : $([ "${EXTENDED_WINDOW}" = "1" ] && echo "enabled (32)" || echo "disabled")"
echo "  Scheduler       : $([ "${USE_SCHEDULER}" = "1" ] && echo "enabled" || echo "disabled")"
echo "  Target completed: ${TARGET_COMPLETED}"
echo "  Output dir      : ${OUTPUT_DIR}"
echo "========================================="

# ---------------------------------------------------------------------------
# Build argument list
# ---------------------------------------------------------------------------
ARGS=(
    "${MODEL}"
    --chunk-size       "${CHUNK_SIZE}"
    --block-length     32
    --max-batch-size   "${MAX_BATCH_SIZE}"
    --max-in-flight    "${MAX_IN_FLIGHT}"
    --num-prompts      "${NUM_PROMPTS}"
    --dataset          "${DATASET}"
    --target-completed-requests "${TARGET_COMPLETED}"
    --output-dir       "${OUTPUT_DIR}"
)

if [ -n "${CONCURRENCY}" ]; then
    ARGS+=(--concurrency "${CONCURRENCY}")
else
    ARGS+=(--request-rate "${REQUEST_RATE}")
fi

[ "${EXTENDED_WINDOW}" = "1" ] && ARGS+=(--extended-window)
[ "${USE_SCHEDULER}"   = "1" ] && ARGS+=(--use-scheduler)
[ -n "${OUTPUT_FILE}"        ] && ARGS+=(--output-file "${OUTPUT_FILE}")

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
python "${SCRIPT_DIR}/run_online_eval.py" "${ARGS[@]}"
