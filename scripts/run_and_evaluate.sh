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
EVAL_OUTPUT_DIR="benchmark_results/evaluations"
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
        --eval-output-dir) EVAL_OUTPUT_DIR="$2"; shift ;;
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
            echo "Options include all flags from run_glrd.sh, plus:"
            echo "  --eval-output-dir <path>     Directory for evaluation results (default: benchmark_results/evaluations)"
            exit 0
            ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

# We need to make sure we're in the right directory structure
cd "$(dirname "$0")/.."

echo "========================================"
echo ">>> Step 1: Running GLRD Compression"
echo "========================================"

bash scripts/run_dglrd.sh \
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
    --loss-cos-type "$LOSS_COS_TYPE" \
    ${DYNAMIC_RANKS:+--dynamic-ranks "$DYNAMIC_RANKS"} \
    ${NO_JOINT_QKV:+--no-joint-qkv}

# Determine the name of the generated model file using the exact logic from D_GLRD.py
MODEL_BASENAME=$(basename "$MODEL_NAME")
SEED_SUFFIX=""
if [ -n "$SEED" ] && [ "$SEED" != "42" ]; then SEED_SUFFIX="_s${SEED}"; fi  # must match D_GLRD.py naming
GENERATED_MODEL_PATH="${OUTPUT_DIR_BASE}/dglrd_${MODEL_BASENAME}_r${RATIO}_g${GRADIENT_EPOCHS}_cb${CALIB_EFF_BATCH_SIZE}${SEED_SUFFIX}.pt"

echo ""
echo "========================================"
echo ">>> Step 2: Running Evaluation"
echo "Model Path Expected: $GENERATED_MODEL_PATH"
echo "========================================"

bash scripts/evaluate.sh \
    --model_base "$MODEL_NAME" \
    --model_path "$GENERATED_MODEL_PATH" \
    --output_dir "$EVAL_OUTPUT_DIR" \
    --seq_len "$SEQLEN" \
    ${DYNAMIC_RANKS:+--low_rank_dict "$DYNAMIC_RANKS"}

echo ""
echo ">>> Run and evaluate macro completed successfully!"
