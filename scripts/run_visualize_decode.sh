#!/bin/bash
# Optimus decode visualization — traces and visualizes chunked decoding on one sample.
#
# Usage:
#   bash scripts/run_visualize_decode.sh <model> [options]
#
# Arguments:
#   model      Model path or HuggingFace repo ID (required).
#
# Options (flags or env vars):
#   --dataset ALIAS          Dataset to sample from.    Env: DATASET         Default: gsm8k
#                              Choices: gsm8k, humaneval, mbpp
#   --sample-index N         Sample index to trace.     Env: SAMPLE_INDEX    Default: 0
#   --chunk-size N           Chunked-decode chunk size. Env: CHUNK_SIZE      Default: 32
#   --extended-window        Enable extended decode window. Env: EXTENDED_WINDOW=1
#   --block-length N         Diffusion block length.    Env: BLOCK_LENGTH    Default: 32
#   --max-new-tokens N       Override max output tokens. Env: MAX_NEW_TOKENS
#   --tp N                   Tensor parallel degree.    Env: TP              Default: 1
#   --output-dir DIR         Output directory.          Env: OUTPUT_DIR      Default: output/decode_trace
#
# Outputs (saved to --output-dir):
#   <stem>.json              Raw step-trace data
#   <stem>_grid.png          Step × position heatmap
#   <stem>_decoded.txt       Per-position decoded tokens and generated text
#
# Examples:
#   # GSM8K sample 0, default chunk size
#   bash scripts/run_visualize_decode.sh JetLM/SDAR-8B-Chat-b32
#
#   # HumanEval sample 5, smaller chunk
#   bash scripts/run_visualize_decode.sh JetLM/SDAR-8B-Chat-b32 --dataset humaneval --sample-index 5 --chunk-size 16
#
#   # LLaDA 2.0 with extended window
#   bash scripts/run_visualize_decode.sh inclusionAI/LLaDA2.0-mini --extended-window
#
#   # Sweep chunk sizes on the same sample
#   for CS in 8 16 32; do
#       bash scripts/run_visualize_decode.sh JetLM/SDAR-8B-Chat-b32 --chunk-size $CS
#   done

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------------------
# Parse positional and flag arguments
# ---------------------------------------------------------------------------
if [[ $# -lt 1 ]]; then
    echo "Usage: bash scripts/run_visualize_decode.sh <model> [options]" >&2
    exit 1
fi

MODEL="$1"; shift

DATASET="${DATASET:-gsm8k}"
SAMPLE_INDEX="${SAMPLE_INDEX:-0}"
CHUNK_SIZE="${CHUNK_SIZE:-32}"
EXTENDED_WINDOW="${EXTENDED_WINDOW:-0}"
BLOCK_LENGTH="${BLOCK_LENGTH:-32}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-}"
TP="${TP:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-output/decode_trace}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset)          DATASET="$2";        shift 2 ;;
        --sample-index)     SAMPLE_INDEX="$2";   shift 2 ;;
        --chunk-size)       CHUNK_SIZE="$2";     shift 2 ;;
        --extended-window)  EXTENDED_WINDOW=1;   shift ;;
        --block-length)     BLOCK_LENGTH="$2";   shift 2 ;;
        --max-new-tokens)   MAX_NEW_TOKENS="$2"; shift 2 ;;
        --tp)               TP="$2";             shift 2 ;;
        --output-dir)       OUTPUT_DIR="$2";     shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

mkdir -p "${OUTPUT_DIR}"

# ---------------------------------------------------------------------------
# Print run configuration
# ---------------------------------------------------------------------------
echo "========================================="
echo "Optimus decode visualization"
echo "  Model          : ${MODEL}"
echo "  Dataset        : ${DATASET}  (sample ${SAMPLE_INDEX})"
echo "  Chunk size     : ${CHUNK_SIZE}"
echo "  Extended window: $([ "${EXTENDED_WINDOW}" = "1" ] && echo "enabled (32)" || echo "disabled")"
echo "  Block length   : ${BLOCK_LENGTH}"
echo "  TP             : ${TP}"
echo "  Output dir     : ${OUTPUT_DIR}"
echo "========================================="

# ---------------------------------------------------------------------------
# Build argument list
# ---------------------------------------------------------------------------
ARGS=(
    "${MODEL}"
    "${DATASET}"
    --sample-index  "${SAMPLE_INDEX}"
    --chunk-size    "${CHUNK_SIZE}"
    --block-length  "${BLOCK_LENGTH}"
    --tp            "${TP}"
    --output-dir    "${OUTPUT_DIR}"
)

[ "${EXTENDED_WINDOW}" = "1" ] && ARGS+=(--extended-window)
[ -n "${MAX_NEW_TOKENS}"     ] && ARGS+=(--max-new-tokens "${MAX_NEW_TOKENS}")

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
python "${SCRIPT_DIR}/run_visualize_decode.py" "${ARGS[@]}"
