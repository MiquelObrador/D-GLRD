#!/bin/bash

# Script to evaluate existing compressed models with dynamic ranks

# Define the experiment details
EXP_DIR="EXPERIMENTS/final_results/llama-7b-dr"
EVAL_DIR="${EXP_DIR}/evaluations"
MODEL_BASE="huggyllama/llama-7b"

mkdir -p "$EVAL_DIR"

# Define the models and their corresponding ratios
MODELS=(
    "${EXP_DIR}/glrd_llama-7b_r0.4_g50_cb8.pt"
    "${EXP_DIR}/glrd_llama-7b_r0.6_g50_cb8.pt"
    "${EXP_DIR}/glrd_llama-7b_r0.8_g50_cb8.pt"
)

RATIOS=(0.4 0.6 0.8)

echo "========================================"
echo "Starting Evaluation for Dynamic Rank Models"
echo "Models: ${MODELS[*]}"
echo "========================================"

for i in "${!MODELS[@]}"; do
    model_path="${MODELS[$i]}"
    ratio="${RATIOS[$i]}"
    
    # Select the dynamic ranks file based on ratio (same as in experiments_dr.sh)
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

    echo ""
    echo "========================================"
    echo ">>> Evaluating Model: $model_path"
    echo ">>> Ratio: $ratio"
    echo ">>> Ranks: $DYNAMIC_RANKS"
    echo "========================================"

    bash scripts/evaluate.sh \
        --model_base "$MODEL_BASE" \
        --model_path "$model_path" \
        --output_dir "$EVAL_DIR" \
        --low_rank_dict "$DYNAMIC_RANKS" \
        --seq_len 2048

    if [ $? -ne 0 ]; then
        echo "Warning: Evaluation for $model_path failed."
    else
        echo "Evaluation for $model_path completed."
    fi
done

echo ""
echo "========================================"
echo "All evaluations finished!"
echo "Results saved in: $EVAL_DIR"
echo "========================================"
