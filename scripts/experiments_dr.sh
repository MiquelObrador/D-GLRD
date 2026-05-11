#!/bin/bash

# Define the experiment details
EXP_TYPE="final_results"
EXP_NAME="llama-7b-dr" # Choose a name for this specific experiment run

# Define the model to evaluate
MODEL="huggyllama/llama-7b"

# Define the compression ratios to experiment with
RATIOS=(0.4 0.6 0.8)

# Define the sequence lengths to experiment with
SEQLENS=(2048)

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
echo "Sequence Lengths: ${SEQLENS[*]}"
echo "Experiment Directory: $EXP_DIR"
echo "========================================"

for ratio in "${RATIOS[@]}"; do
    # Select the dynamic ranks file based on ratio
    if [ "$ratio" == "0.4" ]; then
        DYNAMIC_RANKS="dobi_ranks/Diff-Noremapping-0.4_wikitext2_2048_0806-15:18:12/best_gamma.json"
    elif [ "$ratio" == "0.6" ]; then
        DYNAMIC_RANKS="dobi_ranks/Diff-Noremapping-0.6_wikitext2_2048_0728-16:53:24/best_gamma.json"
    elif [ "$ratio" == "0.8" ]; then
        DYNAMIC_RANKS="dobi_ranks/Diff-Noremapping-0.8_wikitext2_2048_0810-05:20:26/best_gamma.json"
    else
        echo "Warning: No dynamic rank file for ratio $ratio. Skipping..."
        continue
    fi

    for seqlen in "${SEQLENS[@]}"; do
        
        # Determine number of samples based on sequence length
        # to keep the same number of tokens
        if [ "$seqlen" -eq 2048 ]; then
            samples=256
        elif [ "$seqlen" -eq 4096 ]; then
            samples=128
        elif [ "$seqlen" -eq 8192 ]; then
            samples=64
        elif [ "$seqlen" -eq 16384 ]; then
            samples=32
        elif [ "$seqlen" -eq 32768 ]; then
            samples=16
        else
            samples=256 # Default
        fi

        echo ""
        echo "========================================"
        echo ">>> Running experiment for Ratio: $ratio, SeqLen: $seqlen, Samples: $samples"
        echo "========================================"

        # Redirect output to a specific log file
        LOG_FILE="${EXP_DIR}/log_ratio_${ratio}_seqlen_${seqlen}.txt"
        
        bash scripts/run_and_evaluate.sh \
            --model-name "$MODEL" \
            --ratio "$ratio" \
            --seqlen "$seqlen" \
            --calib-samples "$samples" \
            --output-dir-base "$EXP_DIR" \
            --eval-output-dir "$EVAL_DIR" \
            --dynamic-ranks "$DYNAMIC_RANKS" \
            2>&1 | tee "$LOG_FILE"
        
        STATUS=${PIPESTATUS[0]}
        
        if [ $STATUS -ne 0 ]; then
            echo "Warning: Experiment for ratio $ratio, seqlen $seqlen exited with a non-zero status. Continuing to the next..."
        else
            echo "Experiment for ratio $ratio, seqlen $seqlen completed."
        fi
    done
done

echo ""
echo "========================================"
echo "All experiments finished!"
echo "Results saved in: $EXP_DIR"
echo "========================================"
