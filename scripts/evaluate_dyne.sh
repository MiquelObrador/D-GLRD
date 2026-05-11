#!/bin/bash

# Script to evaluate a DyNE-SVD compressed model

MODEL_BASE="huggyllama/llama-7b"
MODEL_PATH="compressed_model.pt"
DYNAMIC_RANKS="dynamic_ranks.json"
OUTPUT_DIR="benchmark_results/dyne"
SEQ_LEN=2048

# Environment check
if [[ "$CONDA_DEFAULT_ENV" != "glrd" ]]; then
    echo "WARNING: You are not in the 'glrd' conda environment. Please run 'conda activate glrd' first."
    # exit 1 # Uncomment to enforce environment
fi

# OOM prevention
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Parse arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model_base) MODEL_BASE="$2"; shift ;;
        --model_path) MODEL_PATH="$2"; shift ;;
        --dynamic_ranks) DYNAMIC_RANKS="$2"; shift ;;
        --output_dir) OUTPUT_DIR="$2"; shift ;;
        --seq_len) SEQ_LEN="$2"; shift ;;
        *) echo "Unknown parameter: $1"; exit 1 ;;
    esac
    shift
done

echo "===================================================="
echo "Evaluating DyNE-SVD Compressed Model"
echo "Base Model:    $MODEL_BASE"
echo "Model Path:    $MODEL_PATH"
echo "Dynamic Ranks: $DYNAMIC_RANKS"
echo "Output Dir:    $OUTPUT_DIR"
echo "===================================================="

# Change to root directory
cd "$(dirname "$0")/.."

PPL_DATASETS=("wikitext2")
ACC_DATASETS=("piqa" "hellaswag" "arc_easy" "winogrande")

# Evaluate Perplexity
for dataset in "${PPL_DATASETS[@]}"; do
    echo ">> Evaluating PPL on $dataset..."
    python evaluate_dyne.py \
        --model-base "$MODEL_BASE" \
        --model-path "$MODEL_PATH" \
        --dynamic-ranks "$DYNAMIC_RANKS" \
        --eval-metric ppl \
        --eval-dataset "$dataset" \
        --seqlen "$SEQ_LEN" \
        --output-dir "$OUTPUT_DIR"
done

# Evaluate Accuracy
for dataset in "${ACC_DATASETS[@]}"; do
    echo ">> Evaluating Accuracy on $dataset..."
    python evaluate_dyne.py \
        --model-base "$MODEL_BASE" \
        --model-path "$MODEL_PATH" \
        --dynamic-ranks "$DYNAMIC_RANKS" \
        --eval-metric accuracy \
        --eval-dataset "$dataset" \
        --seqlen "$SEQ_LEN" \
        --output-dir "$OUTPUT_DIR"
done

echo "Evaluation complete."
