#!/bin/bash
# Build the unmask estimator artifact for the elastic scheduler.
#
# Runs chunked-decode inference on ShareGPT for each chunk size and measures
# how many tokens get unmasked per forward pass per sequence. Saves the
# JSON artifact to scheduler/estimator_configs/unmask_<model_key>_sharegpt.json.
#
# Usage:
#   bash scheduler/build_unmask_estimator.sh <model> [options]
#
# Arguments:
#   model           Model path or HuggingFace repo ID (required).
#
# Options (flags or env vars):
#   --chunk-sizes N...   Chunk sizes to profile.     Env: CHUNK_SIZES   Default: 1 4 8 12 16 24 32
#   --dataset PATH       Dataset path or HF ID.      Env: DATASET       Default: ShareGPT
#   --num-prompts N      Prompts per chunk size.      Env: NUM_PROMPTS   Default: 512
#   --concurrency N      Concurrent requests.         Env: CONCURRENCY   Default: 256
#   --block-length N     Diffusion block length.      Env: BLOCK_LENGTH  Default: 32
#   --tp N               Tensor parallelism degree.   Env: TP            Default: 1
#   --output-dir DIR     Artifact output directory.   Env: OUTPUT_DIR    Default: scheduler/estimator_configs
#
# Outputs:
#   scheduler/estimator_configs/unmask_<model_key>_sharegpt.json  — scheduler artifact
#   scheduler/estimator_configs/unmask_raw_<model_key>_sharegpt/  — per-chunk JSON records
#
# Examples:
#   # SDAR 8B, default chunk sweep
#   bash scheduler/build_unmask_estimator.sh JetLM/SDAR-8B-Chat-b32
#
#   # LLaDA 2.0 mini
#   bash scheduler/build_unmask_estimator.sh inclusionAI/LLaDA2.0-mini
#
#   # Fewer prompts for a quick test
#   bash scheduler/build_unmask_estimator.sh JetLM/SDAR-8B-Chat-b32 --num-prompts 128

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 1 ]]; then
    echo "Usage: bash scheduler/build_unmask_estimator.sh <model> [options]" >&2
    exit 1
fi

MODEL="$1"; shift

CHUNK_SIZES="${CHUNK_SIZES:-1 4 8 12 16 24 32}"
DATASET="${DATASET:-anon8231489123/ShareGPT_Vicuna_unfiltered}"
NUM_PROMPTS="${NUM_PROMPTS:-512}"
CONCURRENCY="${CONCURRENCY:-256}"
BLOCK_LENGTH="${BLOCK_LENGTH:-32}"
TP="${TP:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-scheduler/estimator_configs}"

CHUNK_SIZES_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --chunk-sizes)
            shift
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                CHUNK_SIZES_ARGS+=("$1"); shift
            done ;;
        --dataset)      DATASET="$2";      shift 2 ;;
        --num-prompts)  NUM_PROMPTS="$2";  shift 2 ;;
        --concurrency)  CONCURRENCY="$2";  shift 2 ;;
        --block-length) BLOCK_LENGTH="$2"; shift 2 ;;
        --tp)           TP="$2";           shift 2 ;;
        --output-dir)   OUTPUT_DIR="$2";   shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [[ ${#CHUNK_SIZES_ARGS[@]} -eq 0 ]]; then
    read -r -a CHUNK_SIZES_ARGS <<< "${CHUNK_SIZES}"
fi

mkdir -p "${OUTPUT_DIR}"

echo "========================================="
echo "Unmask estimator profiling"
echo "  Model          : ${MODEL}"
echo "  Chunk sizes    : ${CHUNK_SIZES_ARGS[*]}"
echo "  Dataset        : ${DATASET}"
echo "  Prompts/chunk  : ${NUM_PROMPTS}"
echo "  Concurrency    : ${CONCURRENCY}"
echo "  TP             : ${TP}"
echo "  Output dir     : ${OUTPUT_DIR}"
echo "========================================="

python "${SCRIPT_DIR}/build_unmask_estimator.py" \
    "${MODEL}" \
    --chunk-sizes "${CHUNK_SIZES_ARGS[@]}" \
    --dataset     "${DATASET}" \
    --num-prompts "${NUM_PROMPTS}" \
    --concurrency "${CONCURRENCY}" \
    --block-length "${BLOCK_LENGTH}" \
    --tp          "${TP}" \
    --output-dir  "${OUTPUT_DIR}"
