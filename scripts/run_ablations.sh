#!/bin/bash

# Configuration
MODEL="huggyllama/llama-7b"
PPL_DATASETS=("wikitext2" "c4" "ptb")
ACC_DATASETS=("arc_easy" "arc_challenge" "openbookqa" "winogrande" "hellaswag" "piqa" "mathqa")

ABLATIONS=(
    "GLRD_clean_clean.py"
    "GLRD_noisy_noisy.py"
    "GLRD_mse_weighted.py"
    "GLRD_mse_unweighted.py"
    "GLRD_cosine_weighted.py"
    "GLRD_cosine_unweighted.py"
)

# Output directories specific to the ablations so they don't mix with main results
RESULTS_BASE="ablations_results"
BENCHMARKS_BASE="ablations_benchmarks"

mkdir -p $RESULTS_BASE
mkdir -p $BENCHMARKS_BASE

for script in "${ABLATIONS[@]}"; do
    ablation_name="${script%.py}"
    
    echo "=========================================="
    echo "Running Ablation Compression: $ablation_name"
    echo "=========================================="
    
    OUTPUT_DIR="$RESULTS_BASE/$ablation_name"
    mkdir -p "$OUTPUT_DIR"
    
    # 1. Run compression
    python ablations/$script --model-name $MODEL --output-dir-base $OUTPUT_DIR
    
    # Locate the generated model strictly in the output dir
    MODEL_PATH=$(ls $OUTPUT_DIR/*.pt | head -n 1)
    
    if [ -z "$MODEL_PATH" ]; then
        echo "Error: Compressed model not found for $ablation_name! Skipping evaluation."
        continue
    fi
    
    echo "Successfully generated: $MODEL_PATH"
    echo "Starting Evaluations for $ablation_name..."
    
    # 2. Evaluate Perplexity
    for dataset in "${PPL_DATASETS[@]}"; do
        echo ">> Evaluating $ablation_name on $dataset (Perplexity)"
        python evaluate.py \
            --model_base $MODEL \
            --model_path $MODEL_PATH \
            --eval_metric ppl \
            --eval_dataset $dataset \
            --output_dir "$BENCHMARKS_BASE/$ablation_name"
    done
    
    # 3. Evaluate Accuracy
    for dataset in "${ACC_DATASETS[@]}"; do
        echo ">> Evaluating $ablation_name on $dataset (Accuracy)"
        python evaluate.py \
            --model_base $MODEL \
            --model_path $MODEL_PATH \
            --eval_metric accuracy \
            --eval_dataset $dataset \
            --output_dir "$BENCHMARKS_BASE/$ablation_name"
    done
done

echo "=========================================="
echo "All ablation iterations and evaluations completed!"
echo "Results inside: $RESULTS_BASE/"
echo "Benchmarks inside: $BENCHMARKS_BASE/"
