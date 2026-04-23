#!/bin/bash

# Define the experiment details
EXP_TYPE="softmax_double_loss"  
EXP_NAME="llama7b_experiment" # Choose a name for this specific experiment run

# Define the model to evaluate
MODEL="huggyllama/llama-7b"  # Change this to the desired model, e.g., "hiyouga/llama2-7b-4bit" or "hiyouga/llama2-7b-8bit"

# Define the compression ratios to experiment with
RATIOS=(0.8)

# Go to the root directory
cd "$(dirname "$0")/.."

# Create directory structure
EXP_DIR="EXPERIMENTS/${EXP_TYPE}/${EXP_NAME}"
EVAL_DIR="${EXP_DIR}/evaluations"

mkdir -p "$EXP_DIR"
mkdir -p "$EVAL_DIR"

echo "========================================"
echo "Starting experiments for $MODEL"
echo "Target Ratios: ${RATIOS[*]}"
echo "Experiment Directory: $EXP_DIR"
echo "========================================"

for ratio in "${RATIOS[@]}"; do
    echo ""
    echo "========================================"
    echo ">>> Running experiment for Ratio: $ratio"
    echo "========================================"

    # We are working with llama2-7b, that has 4096 tokens as context window, so we will set the calibration samples to 128 (instead of 256)
    # That way we will have the same number of tokens for calibration as other models with 256 samples and 2048 tokens context window ()
    
    # Redirect output to a specific log file for this ratio
    LOG_FILE="${EXP_DIR}/log_ratio_${ratio}.txt"
    
    bash scripts/run_and_evaluate.sh \
        --model-name "$MODEL" \
        --ratio "$ratio" \
        --output-dir-base "$EXP_DIR" \
        --eval-output-dir "$EVAL_DIR" \
        2>&1 | tee "$LOG_FILE"
    
    STATUS=${PIPESTATUS[0]}
    
    if [ $STATUS -ne 0 ]; then
        echo "Warning: Experiment for ratio $ratio exited with a non-zero status. Continuing to the next..."
    else
        echo "Experiment for ratio $ratio completed."
    fi
done

echo ""
echo "========================================"
echo "All experiments finished!"
echo "Results saved in: $EXP_DIR"
echo "========================================"
