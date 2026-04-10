# mkdir -p ./results_remapping/SmolLM-1.7B
# python GLRD_remapping.py \
#   --model-name "HuggingFaceTB/SmolLM-1.7B" \
#   --ratio 0.6 \
#   --calib-samples 256 \
#   --calib-dataset "wikitext2" \
#   --calib-batch-size 16 \
#   --gradient-epochs 50 \
#   --batch-size 8 \
#   --output-dir-base "results_remapping/SmolLM-1.7B" \
#   > "./results_remapping/SmolLM-1.7B/glrd_remapping_SmolLM-1.7B_r0.6_g50_cb16.log"

# #!/bin/bash
set -euo pipefail

MODEL_BASE="HuggingFaceTB/SmolLM-1.7B"
MODEL_PATH="./results_remapping/SmolLM-1.7B/glrd_remapping_SmolLM-1.7B_r0.6_g50_cb16.pt"

# Accuracy evaluations (no batch size needed)46
ACC_DATASETS=(
  "arc_easy"
  "arc_challenge"
  "openbookqa"
  "winogrande"
  "hellaswag"
  "piqa"
  "mathqa"
)

for DS in "${ACC_DATASETS[@]}"; do
  echo "=== Evaluating accuracy on ${DS} ==="
  python evaluate_remapping.py \
    --model_base "$MODEL_BASE" \
    --model_path "$MODEL_PATH" \
    --eval_metric "accuracy" \
    --eval_dataset "$DS"
  echo
done

# Perplexity evaluations (with batch_size=8)
PPL_DATASETS=("c4" "ptb" "wikitext2")

for DS in "${PPL_DATASETS[@]}"; do
  echo "=== Evaluating perplexity on ${DS} ==="
  python evaluate_remapping.py \
    --model_base "$MODEL_BASE" \
    --model_path "$MODEL_PATH" \
    --eval_metric "ppl" \
    --eval_dataset "$DS" \
    --batch_size 8
  echo
done

echo "All evaluations complete!"