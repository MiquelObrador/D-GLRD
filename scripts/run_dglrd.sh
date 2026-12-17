#!/bin/bash

# Default variables
MODEL_NAME="huggyllama/llama-7b"
SEQLEN=2048
RATIO=0.6
CALIB_SAMPLES=256
CALIB_DATASET="wikitext2"
CALIB_BATCH_SIZE=1
CALIB_EFF_BATCH_SIZE=8
GRADIENT_EPOCHS=50
BATCH_SIZE=1
OUTPUT_DIR_BASE="results"
SEED=42
ACT_FUNC="aware"
QK_ALPHA=1.0
DEFAULT_ALPHA=1.0
LOSS_MSE_TYPE="plain"
LOSS_COS_TYPE="weighted"

# Parse arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model-name) MODEL_NAME="$2"; shift ;;
        --seqlen) SEQLEN="$2"; shift ;;
        --ratio) RATIO="$2"; shift ;;
        --calib-samples) CALIB_SAMPLES="$2"; shift ;;
        --calib-dataset) CALIB_DATASET="$2"; shift ;;
        --calib-batch-size) CALIB_BATCH_SIZE="$2"; shift ;;
        --calib-eff-batch-size) CALIB_EFF_BATCH_SIZE="$2"; shift ;;
        --gradient-epochs) GRADIENT_EPOCHS="$2"; shift ;;
        --batch-size) BATCH_SIZE="$2"; shift ;;
        --output-dir-base) OUTPUT_DIR_BASE="$2"; shift ;;
        --seed) SEED="$2"; shift ;;
        --act-func) ACT_FUNC="$2"; shift ;;
        --qk-alpha) QK_ALPHA="$2"; shift ;;
        --default-alpha) DEFAULT_ALPHA="$2"; shift ;;
        --loss-mse-type) LOSS_MSE_TYPE="$2"; shift ;;
        --loss-cos-type) LOSS_COS_TYPE="$2"; shift ;;
        --dynamic-ranks) DYNAMIC_RANKS="$2"; shift ;;
        --no-joint-qkv) NO_JOINT_QKV="true"; ;;
        -h|--help) 
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  --model-name <name>          HF model identifier (default: huggyllama/llama-7b)"
            echo "  --seqlen <int>               Sequence length (default: 2048)"
            echo "  --ratio <float>              Compression ratio for SVD (default: 0.6)"
            echo "  --calib-samples <int>        Number of calibration samples (default: 256)"
            echo "  --calib-dataset <name>       Calibration dataset (default: wikitext2)"
            echo "  --calib-batch-size <int>     Calib batch size (micro-batch) (default: 1)"
            echo "  --calib-eff-batch-size <int> Effective calib batch size (default: 8)"
            echo "  --gradient-epochs <int>      Gradient epochs (default: 50)"
            echo "  --batch-size <int>           Global data gathering batch size (default: 1)"
            echo "  --output-dir-base <path>     Output directory (default: results)"
            echo "  --seed <int>                 Random seed (default: 42)"
            echo "  --act-func <aware|unaware>   Act function mode (default: aware)"
            echo "  --qk-alpha <float>           QK alpha (default: 1.0)"
            echo "  --default-alpha <float>      Default alpha (default: 1.0)"
            echo "  --loss-mse-type <plain|weighted> MSE type (default: plain)"
            echo "  --loss-cos-type <plain|weighted> Cos type (default: weighted)"
            echo "  --dynamic-ranks <path>       Path to JSON file with dynamic exact low-ranks"
            echo "  --no-joint-qkv               Disable joint optimization for Q, K, and V projections"
            exit 0
            ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

echo "========================================"
echo "Running D-GLRD with the following config:"
echo "Model Name: $MODEL_NAME"
echo "Sequence Length: $SEQLEN"
echo "Ratio: $RATIO"
echo "Calibration Samples: $CALIB_SAMPLES"
echo "Calibration Dataset: $CALIB_DATASET"
echo "Calibration Batch Size (Micro): $CALIB_BATCH_SIZE"
echo "Calibration Effective Batch Size: $CALIB_EFF_BATCH_SIZE"
echo "Gradient Epochs: $GRADIENT_EPOCHS"
echo "Batch Size: $BATCH_SIZE"
echo "Output Directory: $OUTPUT_DIR_BASE"
echo "Seed: $SEED"
echo "Activation Func: $ACT_FUNC"
echo "QK Alpha: $QK_ALPHA"
echo "Default Alpha: $DEFAULT_ALPHA"
echo "Loss MSE Type: $LOSS_MSE_TYPE"
echo "Loss Cos Type: $LOSS_COS_TYPE"
if [ -n "$DYNAMIC_RANKS" ]; then
    echo "Dynamic Ranks: $DYNAMIC_RANKS"
fi
echo "========================================"

# Change to the root so that D_GLRD.py is in the present working directory
cd "$(dirname "$0")/.."

MODEL_BASENAME=$(basename "$MODEL_NAME")
mkdir -p "$OUTPUT_DIR_BASE"
SEED_SUFFIX=""
if [ -n "$SEED" ] && [ "$SEED" != "42" ]; then SEED_SUFFIX="_s${SEED}"; fi  # must match D_GLRD.py naming
LOG_FILE="${OUTPUT_DIR_BASE}/dglrd_${MODEL_BASENAME}_r${RATIO}_g${GRADIENT_EPOCHS}_cb${CALIB_EFF_BATCH_SIZE}${SEED_SUFFIX}.log"

echo "Logging output to: $LOG_FILE"

python D_GLRD.py \
    --model-name "$MODEL_NAME" \
    --seqlen "$SEQLEN" \
    --ratio "$RATIO" \
    --calib-samples "$CALIB_SAMPLES" \
    --calib-dataset "$CALIB_DATASET" \
    --calib-batch-size "$CALIB_BATCH_SIZE" \
    --calib-eff-batch-size "$CALIB_EFF_BATCH_SIZE" \
    --gradient-epochs "$GRADIENT_EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --output-dir-base "$OUTPUT_DIR_BASE" \
    --seed "$SEED" \
    --act-func "$ACT_FUNC" \
    --qk-alpha "$QK_ALPHA" \
    --default-alpha "$DEFAULT_ALPHA" \
    --loss-mse-type "$LOSS_MSE_TYPE" \
    --loss-cos-type "$LOSS_COS_TYPE" ${DYNAMIC_RANKS:+--dynamic-ranks "$DYNAMIC_RANKS"} ${NO_JOINT_QKV:+--no-joint-qkv} > "$LOG_FILE"

echo "D-GLRD execution completed."
