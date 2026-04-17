#!/bin/bash

# Default variables
MODEL_BASE=""
MODEL_PATH=""
OUTPUT_DIR="benchmark_results/evaluations"
SEQ_LEN=2048

# Parse arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model_base) MODEL_BASE="$2"; shift ;;
        --model_path) MODEL_PATH="$2"; shift ;;
        --output_dir) OUTPUT_DIR="$2"; shift ;;
        --seq_len) SEQ_LEN="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

if [ -z "$MODEL_BASE" ] || [ -z "$MODEL_PATH" ]; then
    echo "Usage: $0 --model_base <model_base> --model_path <model_path> [--output_dir <dir>] [--seq_len <seq_len>]"
    echo "Example: $0 --model_base meta-llama/Llama-2-7b-hf --model_path results/model.pt --output_dir benchmark_results/evaluations"
    exit 1
fi

PPL_DATASETS=("wikitext2" "c4" "ptb")
ACC_DATASETS=("arc_easy" "arc_challenge" "openbookqa" "winogrande" "hellaswag" "piqa" "mathqa")

echo "========================================"
echo "Starting evaluation for:"
echo "Model Base: $MODEL_BASE"
echo "Model Path: $MODEL_PATH"
echo "Output Dir: $OUTPUT_DIR"
echo "Sequence Length: $SEQ_LEN"
echo "========================================"

# Change to the root so that `evaluate_remapping.py` is in the present working directory
cd "$(dirname "$0")/.."

# Evaluate Perplexity
for dataset in "${PPL_DATASETS[@]}"; do
    echo ">> Evaluating on $dataset (Perplexity)"
    python evaluate_remapping.py \
        --model_base "$MODEL_BASE" \
        --model_path "$MODEL_PATH" \
        --eval_metric ppl \
        --eval_dataset "$dataset" \
        --seq_len "$SEQ_LEN" \
        --output_dir "$OUTPUT_DIR"
done

# Evaluate Accuracy
for dataset in "${ACC_DATASETS[@]}"; do
    echo ">> Evaluating on $dataset (Accuracy)"
    python evaluate_remapping.py \
        --model_base "$MODEL_BASE" \
        --model_path "$MODEL_PATH" \
        --eval_metric accuracy \
        --eval_dataset "$dataset" \
        --seq_len "$SEQ_LEN" \
        --output_dir "$OUTPUT_DIR"
done

echo "Evaluation completed successfully."
