# #!/bin/bash
set -euo pipefail

MODEL_BASE="huggyllama/llama-7b"
RESULTS_DIR="benchmark_results/uncompressed"
mkdir -p "$RESULTS_DIR"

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
  python evaluate_uncompressed.py \
    --model_base "$MODEL_BASE" \
    --eval_metric "accuracy" \
    --eval_dataset "$DS" \
    --output_dir "$RESULTS_DIR"
  echo
done

# Perplexity evaluations (with batch_size=8)
PPL_DATASETS=("c4" "ptb" "wikitext2")
for DS in "${PPL_DATASETS[@]}"; do
  echo "=== Evaluating perplexity on ${DS} ==="
  python evaluate_uncompressed.py \
    --model_base "$MODEL_BASE" \
    --eval_metric "ppl" \
    --eval_dataset "$DS" \
    --batch_size 1 \
    --output_dir "$RESULTS_DIR"
  echo
done

echo "All evaluations complete!"