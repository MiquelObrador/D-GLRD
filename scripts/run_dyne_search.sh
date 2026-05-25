#!/bin/bash

# Default variables
MODEL_NAME="facebook/opt-6.7b"
SEQLEN=2048
RATIO=0.8
CALIB_SAMPLES=128
CALIB_DATASET="wikitext2"
BATCH_SIZE=1
OUTPUT_FILE="opt-6.7b_r0.8_h0.1.json"
WHITENING_CACHE="opt6.7b-whitened.pt"
DOBI="false"
LB=0.0
UB=1.0
BOUNDS_ARGS=""
RANK_STEP=32
INIT="lower"
TARGET_HETERO="0.1"

# Parse arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model-name) MODEL_NAME="$2"; shift ;;
        --seqlen) SEQLEN="$2"; shift ;;
        --ratio) RATIO="$2"; shift ;;
        --calib-samples) CALIB_SAMPLES="$2"; shift ;;
        --calib-dataset) CALIB_DATASET="$2"; shift ;;
        --batch-size) BATCH_SIZE="$2"; shift ;;
        --output-file) OUTPUT_FILE="$2"; shift ;;
        --whitening-cache) WHITENING_CACHE="$2"; shift ;;
        --dobi) DOBI="true" ;;
        --lb) LB="$2"; shift ;;
        --ub) UB="$2"; shift ;;
        --bounds) BOUNDS_ARGS="$2 $3"; shift 2 ;;
        --rank-step) RANK_STEP="$2"; shift ;;
        --init) INIT="$2"; shift ;;
        --target-hetero) TARGET_HETERO="$2"; shift ;;
        -h|--help) 
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  --model-name <name>      HF model identifier (default: huggyllama/llama-7b)"
            echo "  --seqlen <int>           Sequence length (default: 2048)"
            echo "  --ratio <float>          Target compression ratio (default: 0.6)"
            echo "  --calib-samples <int>    Calibration samples (default: 128)"
            echo "  --calib-dataset <name>   Calibration dataset (default: wikitext2)"
            echo "  --batch-size <int>       Batch size (default: 1)"
            echo "  --output-file <path>     JSON output file (default: dynamic_ranks_scipy.json)"
            echo "  --whitening-cache <path> Path to SVD cache file"
            echo "  --dobi                   Enable Dobi-SVD constraints"
            echo "  --lb <float>             Lower bound multiplier (default: 0.0)"
            echo "  --ub <float>             Upper bound multiplier (default: 1.0)"
            echo "  --bounds <lb> <ub>       Set lower and upper bound multipliers"
            echo "  --rank-step <int>        Rank hardware alignment step (default: 32)"
            echo "  --init <strategy>        Solver initialization: proportional, mean, lower, upper, random, uniform (default: lower)"
            echo "  --target-hetero <float>  Target maximum heterogeneity (default: None)"
            exit 0
            ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

echo "========================================"
echo "Running DyNE Search with the following config:"
echo "Model Name: $MODEL_NAME"
echo "Sequence Length: $SEQLEN"
echo "Ratio: $RATIO"
echo "Calibration Samples: $CALIB_SAMPLES"
echo "Calibration Dataset: $CALIB_DATASET"
echo "Batch Size: $BATCH_SIZE"
echo "Output File: $OUTPUT_FILE"
if [ -n "$WHITENING_CACHE" ]; then
    echo "Whitening Cache: $WHITENING_CACHE"
fi
echo "DOBI-SVD constraint: $DOBI"
if [ -n "$BOUNDS_ARGS" ]; then
    echo "Bounds Multipliers: $BOUNDS_ARGS"
else
    echo "Lower Bound: $LB"
    echo "Upper Bound: $UB"
fi
echo "Rank Step: $RANK_STEP"
echo "Initialization: $INIT"
if [ -n "$TARGET_HETERO" ]; then
    echo "Target Heterogeneity: $TARGET_HETERO"
fi
echo "========================================"

# Change to workspace root directory
cd "$(dirname "$0")/.."

# Build execution command
CMD="python DYNE_Searching.py \
    --model-name \"$MODEL_NAME\" \
    --seqlen \"$SEQLEN\" \
    --ratio \"$RATIO\" \
    --calib-samples \"$CALIB_SAMPLES\" \
    --calib-dataset \"$CALIB_DATASET\" \
    --batch-size \"$BATCH_SIZE\" \
    --output-file \"$OUTPUT_FILE\" \
    --rank-step \"$RANK_STEP\" \
    --init \"$INIT\""

if [ -n "$WHITENING_CACHE" ]; then
    CMD="$CMD --whitening-cache \"$WHITENING_CACHE\""
fi

if [ "$DOBI" = "true" ]; then
    CMD="$CMD --dobi"
fi

if [ -n "$BOUNDS_ARGS" ]; then
    CMD="$CMD --bounds $BOUNDS_ARGS"
else
    CMD="$CMD --lb \"$LB\" --ub \"$UB\""
fi

if [ -n "$TARGET_HETERO" ]; then
    CMD="$CMD --target-hetero \"$TARGET_HETERO\""
fi

# Execute command
echo "Executing: $CMD"
eval $CMD

echo "DyNE Search completed."
