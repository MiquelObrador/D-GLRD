#!/bin/bash

# Default values
EXP_TYPE="final_results_dobi"
MODEL="meta-llama/Llama-3.1-8B"
MODEL_PREFIX="llama3-8b"
SEQ_LEN=2048
SAMPLES=256
declare -a EXPERIMENTS=(
    "0.6 0.1"
    "0.5 0.1"
)

# Parse command line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model) MODEL="$2"; shift ;;
        --model-prefix) MODEL_PREFIX="$2"; shift ;;
        --seq-len) SEQ_LEN="$2"; shift ;;
        --samples) SAMPLES="$2"; shift ;;
        --exp-type) EXP_TYPE="$2"; shift ;;
        --experiments)
            # Expecting format: "ratio1 hetero1,ratio2 hetero2"
            IFS=',' read -ra exp_array <<< "$2"
            EXPERIMENTS=("${exp_array[@]}")
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  --model <name>         Model to evaluate (default: $MODEL)"
            echo "  --model-prefix <name>  Prefix for naming, e.g., llama2-7b (default: $MODEL_PREFIX)"
            echo "  --seq-len <num>        Sequence length (default: $SEQ_LEN)"
            echo "  --samples <num>        Calibration samples (default: $SAMPLES)"
            echo "  --exp-type <name>      Experiment type/folder (default: $EXP_TYPE)"
            echo "  --experiments <list>   Comma-separated list of 'ratio hetero' pairs (default: '0.6 0.1,0.5 0.1')"
            exit 0
            ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

# Go to the root directory
cd "$(dirname "$0")/.."

echo "========================================"
echo "Starting DOBI experiments for $MODEL"
echo "Sequence Length: $SEQ_LEN"
echo "Calibration Samples: $SAMPLES"
echo "Experiments: ${EXPERIMENTS[*]}"
echo "========================================"

for exp in "${EXPERIMENTS[@]}"; do
    read -r ratio hetero <<< "$exp"
    
    EXP_NAME="${MODEL_PREFIX}-dobi-${hetero}_hetero"
    EXP_DIR="EXPERIMENTS/${EXP_TYPE}/${EXP_NAME}"
    EVAL_DIR="${EXP_DIR}/evaluations"
    
    mkdir -p "$EXP_DIR"
    mkdir -p "$EVAL_DIR"
    
    # Check for the dynamic ranks JSON file for DOBI
    NEW_FORMAT="${MODEL_PREFIX}_r${ratio}_h${hetero}_dobi.json"
    OLD_FORMAT="dynamic_ranks_r${ratio}_nobounds_hetero${hetero}_dobi.json"
    
    if [ -f "$NEW_FORMAT" ]; then
        DYNAMIC_RANKS="$NEW_FORMAT"
    elif [ -f "$OLD_FORMAT" ]; then
        DYNAMIC_RANKS="$OLD_FORMAT"
    else
        # Default to new format if neither exists
        DYNAMIC_RANKS="$NEW_FORMAT"
    fi
    
    LOG_FILE="${EXP_DIR}/log_ratio_${ratio}_seqlen_${SEQ_LEN}.txt"
    
    echo ""
    echo "========================================"
    echo ">>> Running DOBI experiment: Ratio $ratio, Heterogeneity $hetero"
    echo ">>> Config JSON: $DYNAMIC_RANKS"
    echo ">>> Output Dir:  $EXP_DIR"
    echo ">>> Log File:    $LOG_FILE"
    echo "========================================"
    
    bash scripts/run_and_evaluate_remapping.sh \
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
        echo "Warning: DOBI experiment for ratio $ratio, heterogeneity $hetero exited with status $STATUS. Continuing to next..."
    else
        echo "DOBI experiment for ratio $ratio, heterogeneity $hetero completed."
    fi
done

echo ""
echo "========================================"
echo "All DOBI experiments finished!"
echo "========================================"
