#!/bin/bash
# Build the forward-time estimator artifact for the elastic scheduler.
#
# Profiles model forward times at each (batch_size, chunk_size) combination
# using fixed-length synthetic I/O requests, then fits and saves the JSON
# artifact to scheduler/estimator_configs/fwd_<model_key>.json.
#
# Usage:
#   bash scheduler/build_fwd_estimator.sh <model> [options]
#
# Arguments:
#   model           Model path or HuggingFace repo ID (required).
#
# Options (flags or env vars):
#   --batch-sizes N...   Batch sizes to sweep.       Env: BATCH_SIZES   Default: 1 2 4 8 16 32 64 128 256
#   --chunk-sizes N...   Chunk sizes to sweep.       Env: CHUNK_SIZES   Default: 1 4 8 12 16 24 32
#   --fixed-input-len N  Fixed input token length.   Env: FIXED_INPUT   Default: 32
#   --fixed-output-len N Fixed output token length.  Env: FIXED_OUTPUT  Default: 512
#   --block-length N     Diffusion block length.     Env: BLOCK_LENGTH  Default: 32
#   --num-repeats N      Timing repeats per point.   Env: NUM_REPEATS   Default: 2
#   --tp N               Tensor parallelism degree.  Env: TP            Default: 1
#   --output-dir DIR     Artifact output directory.  Env: OUTPUT_DIR    Default: scheduler/estimator_configs
#
# Outputs:
#   scheduler/estimator_configs/fwd_<model_key>.json        — scheduler artifact
#   scheduler/estimator_configs/fwd_profile_<model_key>.csv — profiling data
#
# Examples:
#   # SDAR 8B, default sweep
#   bash scheduler/build_fwd_estimator.sh JetLM/SDAR-8B-Chat-b32
#
#   # LLaDA 2.0 mini
#   bash scheduler/build_fwd_estimator.sh inclusionAI/LLaDA2.0-mini
#
#   # TP=2 with custom batch sizes
#   bash scheduler/build_fwd_estimator.sh JetLM/SDAR-8B-Chat-b32 --tp 2 --batch-sizes 1 4 16 64 256

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 1 ]]; then
    echo "Usage: bash scheduler/build_fwd_estimator.sh <model> [options]" >&2
    exit 1
fi

MODEL="$1"; shift

BATCH_SIZES="${BATCH_SIZES:-1 2 4 8 16 32 64 128 256}"
CHUNK_SIZES="${CHUNK_SIZES:-1 4 8 12 16 24 32}"
FIXED_INPUT="${FIXED_INPUT:-32}"
FIXED_OUTPUT="${FIXED_OUTPUT:-512}"
BLOCK_LENGTH="${BLOCK_LENGTH:-32}"
NUM_REPEATS="${NUM_REPEATS:-2}"
TP="${TP:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-scheduler/estimator_configs}"

# Parse remaining flags into arrays for multi-value support
BATCH_SIZES_ARGS=()
CHUNK_SIZES_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --batch-sizes)
            shift
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                BATCH_SIZES_ARGS+=("$1"); shift
            done ;;
        --chunk-sizes)
            shift
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                CHUNK_SIZES_ARGS+=("$1"); shift
            done ;;
        --fixed-input-len)  FIXED_INPUT="$2";   shift 2 ;;
        --fixed-output-len) FIXED_OUTPUT="$2";  shift 2 ;;
        --block-length)     BLOCK_LENGTH="$2";  shift 2 ;;
        --num-repeats)      NUM_REPEATS="$2";   shift 2 ;;
        --tp)               TP="$2";            shift 2 ;;
        --output-dir)       OUTPUT_DIR="$2";    shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

# Fall back to env-var values if no flag was given
if [[ ${#BATCH_SIZES_ARGS[@]} -eq 0 ]]; then
    read -r -a BATCH_SIZES_ARGS <<< "${BATCH_SIZES}"
fi
if [[ ${#CHUNK_SIZES_ARGS[@]} -eq 0 ]]; then
    read -r -a CHUNK_SIZES_ARGS <<< "${CHUNK_SIZES}"
fi

mkdir -p "${OUTPUT_DIR}"

echo "========================================="
echo "Forward-time estimator profiling"
echo "  Model          : ${MODEL}"
echo "  Batch sizes    : ${BATCH_SIZES_ARGS[*]}"
echo "  Chunk sizes    : ${CHUNK_SIZES_ARGS[*]}"
echo "  Fixed I/O      : ${FIXED_INPUT} in / ${FIXED_OUTPUT} out tokens"
echo "  Repeats/point  : ${NUM_REPEATS}"
echo "  TP             : ${TP}"
echo "  Output dir     : ${OUTPUT_DIR}"
echo "========================================="

python "${SCRIPT_DIR}/build_fwd_estimator.py" \
    "${MODEL}" \
    --batch-sizes "${BATCH_SIZES_ARGS[@]}" \
    --chunk-sizes "${CHUNK_SIZES_ARGS[@]}" \
    --fixed-input-len  "${FIXED_INPUT}" \
    --fixed-output-len "${FIXED_OUTPUT}" \
    --block-length     "${BLOCK_LENGTH}" \
    --num-repeats      "${NUM_REPEATS}" \
    --tp               "${TP}" \
    --output-dir       "${OUTPUT_DIR}"
