#!/bin/bash

# Default variables
MODEL_BASE=""
MODEL_PATH=""
OUTPUT_DIR="benchmark_results/evaluations"
SEQ_LEN=2048
LOW_RANK_DICT=""

# Parse arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model_base) MODEL_BASE="$2"; shift ;;
        --model_path) MODEL_PATH="$2"; shift ;;
        --output_dir) OUTPUT_DIR="$2"; shift ;;
        --seq_len) SEQ_LEN="$2"; shift ;;
        --low_rank_dict) LOW_RANK_DICT="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

if [ -z "$MODEL_BASE" ] || [ -z "$MODEL_PATH" ]; then
    echo "Usage: $0 --model_base <model_base> --model_path <model_path> [--output_dir <dir>] [--seq_len <seq_len>] [--low_rank_dict <path>]"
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
echo "Low Rank Dict: $LOW_RANK_DICT"
echo "========================================"

# Change to the root so that `evaluate.py` is in the present working directory
cd "$(dirname "$0")/.."

# Evaluate Perplexity
for dataset in "${PPL_DATASETS[@]}"; do
    echo ">> Evaluating on $dataset (Perplexity)"
    python evaluate.py \
        --model_base "$MODEL_BASE" \
        --model_path "$MODEL_PATH" \
        --eval_metric ppl \
        --batch_size 1 \
        --eval_dataset "$dataset" \
        --seq_len "$SEQ_LEN" \
        --output_dir "$OUTPUT_DIR" \
        ${LOW_RANK_DICT:+--low_rank_dict_path "$LOW_RANK_DICT"}
done

# Evaluate Accuracy
for dataset in "${ACC_DATASETS[@]}"; do
    echo ">> Evaluating on $dataset (Accuracy)"
    python evaluate.py \
        --model_base "$MODEL_BASE" \
        --model_path "$MODEL_PATH" \
        --eval_metric accuracy \
        --eval_dataset "$dataset" \
        --seq_len "$SEQ_LEN" \
        --output_dir "$OUTPUT_DIR" \
        ${LOW_RANK_DICT:+--low_rank_dict_path "$LOW_RANK_DICT"}
done

echo "Evaluation completed successfully."
