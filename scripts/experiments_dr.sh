#!/bin/bash

# Define the experiment details
EXP_TYPE="final_results_dr"

# Define the model to evaluate
MODEL="huggyllama/llama-7b"
SEQ_LEN=2048
SAMPLES=256

# Go to the root directory
cd "$(dirname "$0")/.."

# List of remaining experiments: (Ratio, Heterogeneity)
# 1. 0.6 with 0.1 heterogeneity -> dynamic_ranks_r0.6_nobounds_hetero0.1.json
# 2. 0.4 with 0.2 heterogeneity -> dynamic_ranks_r0.4_nobounds_hetero0.2.json
# 3. 0.8 with 0.15 heterogeneity -> dynamic_ranks_r0.8_nobounds_hetero0.15.json
# 4. 0.4 with 0.15 heterogeneity -> dynamic_ranks_r0.4_nobounds_hetero0.15.json

declare -a EXPERIMENTS=(
    "0.6 0.1"
    "0.4 0.2"
    "0.8 0.15"
    "0.4 0.15"
)

echo "========================================"
echo "Starting left grid-search experiments for $MODEL"
echo "Sequence Length: $SEQ_LEN"
echo "Calibration Samples: $SAMPLES"
echo "========================================"

for exp in "${EXPERIMENTS[@]}"; do
    read -r ratio hetero <<< "$exp"
    
    EXP_NAME="llama-7b-dr-${hetero}_hetero"
    EXP_DIR="EXPERIMENTS/${EXP_TYPE}/${EXP_NAME}"
    EVAL_DIR="${EXP_DIR}/evaluations"
    
    mkdir -p "$EXP_DIR"
    mkdir -p "$EVAL_DIR"
    
    DYNAMIC_RANKS="dynamic_ranks_r${ratio}_nobounds_hetero${hetero}.json"
    LOG_FILE="${EXP_DIR}/log_ratio_${ratio}_seqlen_${SEQ_LEN}.txt"
    
    echo ""
    echo "========================================"
    echo ">>> Running experiment: Ratio $ratio, Heterogeneity $hetero"
    echo ">>> Config JSON: $DYNAMIC_RANKS"
    echo ">>> Output Dir:  $EXP_DIR"
    echo ">>> Log File:    $LOG_FILE"
    echo "========================================"
    
    bash scripts/run_and_evaluate.sh \
        --model-name "$MODEL" \
        --ratio "$ratio" \
        --seqlen "$SEQ_LEN" \
        --calib-samples "$SAMPLES" \
        --output-dir-base "$EXP_DIR" \
        --eval-output-dir "$EVAL_DIR" \
        --dynamic-ranks "$DYNAMIC_RANKS" \
        2>&1 | tee "$LOG_FILE"
        
    STATUS=${PIPESTATUS[0]}
    
    if [ $STATUS -ne 0 ]; then
        echo "Warning: Experiment for ratio $ratio, heterogeneity $hetero exited with status $STATUS. Continuing to next..."
    else
        echo "Experiment for ratio $ratio, heterogeneity $hetero completed."
    fi
done

echo ""
echo "========================================"
echo "All remaining experiments finished!"
echo "========================================"
