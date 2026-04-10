# mkdir -p ./results/llama7b
# python GLRD.py \
#   --model-name "huggyllama/llama-7b" \
#   --ratio 0.6 \
#   --calib-samples 256 \
#   --calib-dataset "wikitext2" \
#   --calib-batch-size 16 \
#   --gradient-epochs 50 \
#   --batch-size 8 \
#   --output-dir-base "results/llama7b" \
#   > "./results/llama7b/glrd_llama7b_r0.6_g50_cb16.log"

# #!/bin/bash
set -euo pipefail

MODEL_BASE="huggyllama/llama-7b"
MODEL_PATH="results/llama7b/glrd_llama-7b_r0.6_g50_cb16.pt"
RESULTS_DIR="benchmark_results/no_remap/llama7b"

# Accuracy evaluations (no batch size needed)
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
  python evaluate.py \
    --model_base "$MODEL_BASE" \
    --model_path "$MODEL_PATH" \
    --eval_metric "accuracy" \
    --eval_dataset "$DS" \
    ----output_dir "$RESULTS_DIR"
  echo
done

# Perplexity evaluations (with batch_size=8)
PPL_DATASETS=("c4" "ptb" "wikitext2")
for DS in "${PPL_DATASETS[@]}"; do
  echo "=== Evaluating perplexity on ${DS} ==="
  python evaluate.py \
    --model_base "$MODEL_BASE" \
    --model_path "$MODEL_PATH" \
    --eval_metric "ppl" \
    --eval_dataset "$DS" \
    --batch_size 8 \
    --output_dir "$RESULTS_DIR"
  echo
done

echo "All evaluations complete!"