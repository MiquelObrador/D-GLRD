mkdir -p ./results/Mistral-7B-v0.1
python GLRD.py \
  --model-name "mistralai/Mistral-7B-v0.1" \
  --ratio 0.6 \
  --calib-samples 64 \
  --seqlen 8192 \
  --calib-dataset "wikitext2" \
  --calib-batch-size 4 \
  --gradient-epochs 50 \
  --batch-size 2 \
  --output-dir-base "results/Mistral-7B-v0.1" \
  > "./results/Mistral-7B-v0.1/glrd_Mistral-7B-v0.1_r0.6_g50_cb16.log"

# #!/bin/bash
set -euo pipefail

MODEL_BASE="mistralai/Mistral-7B-v0.1"
MODEL_PATH="results/Mistral-7B-v0.1/glrd_Mistral-7B-v0.1_r0.6_g50_cb16.pt"
RESULTS_DIR="benchmark_results/no_remap/mistral_7b"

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
  python evaluate.py \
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
  python evaluate.py \
    --model_base "$MODEL_BASE" \
    --model_path "$MODEL_PATH" \
    --eval_metric "ppl" \
    --eval_dataset "$DS" \
    --batch_size 8
  echo
done

echo "All evaluations complete!"