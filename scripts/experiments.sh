#!/bin/bash

# Define the model to evaluate
MODEL="huggyllama/llama-7b"  # Change this to the desired model, e.g., "hiyouga/llama2-7b-4bit" or "hiyouga/llama2-7b-8bit"

# Define the compression ratios to experiment with
RATIOS=(0.8)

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

    # We are working with llama2-7b, that has 4096 tokens as context window, so we will set the calibration samples to 128 (instead of 256)
    # That way we will have the same number of tokens for calibration as other models with 256 samples and 2048 tokens context window ()
    
    bash scripts/run_and_evaluate.sh --model-name "$MODEL" --ratio "$ratio"
    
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
