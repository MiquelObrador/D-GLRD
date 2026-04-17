#!/bin/bash

# Define the model to evaluate
MODEL="huggyllama/llama-7b"

# Define the compression ratios to experiment with
RATIOS=(0.8 0.6 0.4)

# Go to the root directory
cd "$(dirname "$0")/.."

echo "========================================"
echo "Starting experiments for $MODEL"
echo "Target Ratios: ${RATIOS[*]}"
echo "========================================"

for ratio in "${RATIOS[@]}"; do
    echo ""
    echo "========================================"
    echo ">>> Running experiment for Ratio: $ratio"
    echo "========================================"
    
    bash scripts/run_and_evaluate_remapping.sh --model-name "$MODEL" --ratio "$ratio"
    
    if [ $? -ne 0 ]; then
        echo "Warning: Experiment for ratio $ratio exited with a non-zero status. Continuing to the next..."
    else
        echo "Experiment for ratio $ratio completed."
    fi
done

echo ""
echo "========================================"
echo "All experiments finished!"
echo "========================================"
