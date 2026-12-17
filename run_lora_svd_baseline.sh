#!/bin/bash
# =============================================================================
# SVD + LoRA Baseline — LLaMA-7B at multiple compression ratios
# NeurIPS Rebuttal Experiments
# =============================================================================
# Usage:
#   bash run_lora_svd_baseline.sh              # all ratios
#   bash run_lora_svd_baseline.sh 0.6 0.8      # specific ratios only
# =============================================================================

set -euo pipefail

MODEL="huggyllama/llama-7b"
OUTPUT_DIR="results_lora"
SEQLEN=2048
NSAMPLES=256
SEED=42
EPOCHS=50
MICRO_BATCH=1
EFF_BATCH=8
LR=5e-4
LR_MIN=1e-6
GRAD_CLIP=5.0
LORA_ALPHA_MULT=2.0   # alpha = LORA_ALPHA_MULT * r

# Ratios to sweep (default: 0.3 0.4 0.5 0.6 0.7 0.8)
# Override by passing ratios as positional args: bash run_lora_svd_baseline.sh 0.5 0.6
if [ "$#" -gt 0 ]; then
    RATIOS=("$@")
else
    RATIOS=(0.3 0.4 0.5 0.6 0.7 0.8)
fi

mkdir -p "$OUTPUT_DIR"
LOG_DIR="${OUTPUT_DIR}/logs"
mkdir -p "$LOG_DIR"

echo "============================================================"
echo " SVD + LoRA Baseline Sweep"
echo " Model   : $MODEL"
echo " Ratios  : ${RATIOS[*]}"
echo " Output  : $OUTPUT_DIR"
echo " Logs    : $LOG_DIR"
echo "============================================================"

TOTAL=${#RATIOS[@]}
IDX=0

for RATIO in "${RATIOS[@]}"; do
    IDX=$((IDX + 1))
    TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')
    LOG_FILE="${LOG_DIR}/lora_svd_r${RATIO}.log"

    echo ""
    echo "------------------------------------------------------------"
    echo "[$IDX/$TOTAL]  ratio=$RATIO  |  started at $TIMESTAMP"
    echo "  Log → $LOG_FILE"
    echo "------------------------------------------------------------"

    python lora_svd_baseline.py \
        --model-name        "$MODEL" \
        --ratio             "$RATIO" \
        --seqlen            "$SEQLEN" \
        --nsamples          "$NSAMPLES" \
        --seed              "$SEED" \
        --epochs            "$EPOCHS" \
        --micro-batch       "$MICRO_BATCH" \
        --eff-batch         "$EFF_BATCH" \
        --lr                "$LR" \
        --lr-min            "$LR_MIN" \
        --grad-clip         "$GRAD_CLIP" \
        --lora-alpha-multiplier "$LORA_ALPHA_MULT" \
        --output-dir        "$OUTPUT_DIR" \
        2>&1 | tee "$LOG_FILE"

    EXIT_CODE=${PIPESTATUS[0]}
    if [ "$EXIT_CODE" -ne 0 ]; then
        echo ""
        echo "  [ERROR] ratio=$RATIO exited with code $EXIT_CODE. Check $LOG_FILE"
        echo "  Continuing to next ratio ..."
    else
        echo ""
        echo "  [OK] ratio=$RATIO complete."
    fi

done

# ------------------------------------------------------------------
# Print consolidated summary from all JSON result files
# ------------------------------------------------------------------
echo ""
echo "============================================================"
echo " CONSOLIDATED RESULTS (NeurIPS Table)"
echo "============================================================"
printf "%-8s %-10s %-10s %-10s %-10s %-10s %-12s %-12s\n" \
    "Ratio" "LoRA-r" "Params(M)" "Wiki2-PPL" "PTB-PPL" "C4-PPL" "Avg-Acc(%)" "VRAM(GB)"

for RATIO in "${RATIOS[@]}"; do
    JSON="${OUTPUT_DIR}/lora_svd_results_r${RATIO}.json"
    if [ -f "$JSON" ]; then
        python3 - <<EOF
import json, sys
with open("$JSON") as f:
    d = json.load(f)
acc = d.get("avg_zeroshot_acc")
acc_str = f"{acc*100:.2f}" if acc is not None else "N/A"
print(f"{d['svd_ratio']:<8.1f} "
      f"{d['lora_r']:<10} "
      f"{d['trainable_params_M']:<10.2f} "
      f"{d['ppl_wikitext2']:<10.2f} "
      f"{d['ppl_ptb']:<10.2f} "
      f"{d['ppl_c4']:<10.2f} "
      f"{acc_str:<12} "
      f"{d['peak_vram_gb']:<12.2f}")
EOF
    else
        printf "%-8s  (no results file found)\n" "$RATIO"
    fi
done

echo "============================================================"
echo "Done. All results saved in: $OUTPUT_DIR"
