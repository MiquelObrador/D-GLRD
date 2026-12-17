#!/bin/bash

# Configuration
RATIO=0.6
MODELS=("EleutherAI/pythia-1.4b")

ACC_DATASETS=(
  "arc_easy"
  "arc_challenge"
  "openbookqa"
  "winogrande"
  "hellaswag"
  "piqa"
  "mathqa"
)

PPL_DATASETS=("c4" "ptb" "wikitext2")

echo "Starting SVD-LLM and Swift-SVD compression experiments..."

for MODEL in "${MODELS[@]}"; do
    echo "=================================================="
    echo "Processing model: $MODEL"
    echo "=================================================="
    
    MODEL_SUFFIX=$(basename "$MODEL")

    # Run SVD-LLM
    echo "Running SVD-LLM on $MODEL with ratio $RATIO..."
    python svd_llm/svd_llm.py \
        --model-name "$MODEL" \
        --ratio $RATIO \
        --seqlen 2048 \
        --calib-batch-size 8 \
        --output-dir-base svd_llm/results \
        > "svd_llm/results/SVD_LLM_${MODEL_SUFFIX}_r${RATIO}.log"
        
    SVD_MODEL_PATH="svd_llm/results/SVD_LLM_${MODEL_SUFFIX}_r${RATIO}_cs256_s42.pt"

    echo "Evaluating SVD-LLM..."
    for DS in "${ACC_DATASETS[@]}"; do
        echo "=== Evaluating accuracy on ${DS} for SVD-LLM ==="
        python evaluate.py --model_base "$MODEL" --model_path "$SVD_MODEL_PATH" --eval_metric "accuracy" --eval_dataset "$DS" --batch_size 1 --output_dir "svd_llm/benchmark_results"
    done
    for DS in "${PPL_DATASETS[@]}"; do
        echo "=== Evaluating perplexity on ${DS} for SVD-LLM ==="
        python evaluate.py --model_base "$MODEL" --model_path "$SVD_MODEL_PATH" --eval_metric "ppl" --eval_dataset "$DS" --batch_size 1 --output_dir "svd_llm/benchmark_results"
    done

    # Run Swift-SVD
    echo "Running Swift-SVD on $MODEL with ratio $RATIO..."
    python swift_svd/swift_svd.py \
        --model-name "$MODEL" \
        --ratio $RATIO \
        --batch-size 8 \
        --seqlen 2048 \
        --output-dir swift_svd/results \
        > "swift_svd/results/swiftsvd_${MODEL_SUFFIX}_r${RATIO}.log"
        
    SWIFT_MODEL_PATH="swift_svd/results/swiftsvd_${MODEL_SUFFIX}_r${RATIO}.pt"

    echo "Evaluating Swift-SVD..."
    for DS in "${ACC_DATASETS[@]}"; do
        echo "=== Evaluating accuracy on ${DS} for Swift-SVD ==="
        python evaluate.py --model_base "$MODEL" --model_path "$SWIFT_MODEL_PATH" --eval_metric "accuracy" --eval_dataset "$DS" --batch_size 1 --output_dir "swift_svd/benchmark_results"
    done
    for DS in "${PPL_DATASETS[@]}"; do
        echo "=== Evaluating perplexity on ${DS} for Swift-SVD ==="
        python evaluate.py --model_base "$MODEL" --model_path "$SWIFT_MODEL_PATH" --eval_metric "ppl" --eval_dataset "$DS" --batch_size 1 --output_dir "swift_svd/benchmark_results"
    done

done

echo "All experiments and evaluations completed!"
