set -euo pipefail

MODEL_BASE="meta-llama/Llama-2-7b-hf"
MODEL_PATH="results/Llama-2-7b/glrd_remapping_Llama-2-7b-hf_r0.6_g50_cb8.pt"
RESULTS_DIR="benchmark_results/remapping/llama-2-7b"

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
  python evaluate_remapping.py \
    --model_base "$MODEL_BASE" \
    --model_path "$MODEL_PATH" \
    --eval_metric "accuracy" \
    --eval_dataset "$DS" \
    --output_dir "$RESULTS_DIR"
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
    --batch_size 8 \
    --output_dir "$RESULTS_DIR"
  echo
done

echo "All evaluations complete!"

set -euo pipefail

MODEL_BASE="huggyllama/llama-7b"
MODEL_PATH="results_remapping/llama7b/glrd_remapping_llama-7b_r0.4_g50_cb16.pt"
RESULTS_DIR="benchmark_results/remapping/llama7b"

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
  python evaluate_remapping.py \
    --model_base "$MODEL_BASE" \
    --model_path "$MODEL_PATH" \
    --eval_metric "accuracy" \
    --eval_dataset "$DS" \
    --output_dir "$RESULTS_DIR"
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
    --batch_size 8 \
    --output_dir "$RESULTS_DIR"
  echo
done

echo "All evaluations complete!"

set -euo pipefail

MODEL_BASE="huggyllama/llama-7b"
MODEL_PATH="results_remapping/llama7b/glrd_remapping_llama-7b_r0.8_g50_cb16.pt"
RESULTS_DIR="benchmark_results/remapping/llama7b"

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
  python evaluate_remapping.py \
    --model_base "$MODEL_BASE" \
    --model_path "$MODEL_PATH" \
    --eval_metric "accuracy" \
    --eval_dataset "$DS" \
    --output_dir "$RESULTS_DIR"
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
    --batch_size 8 \
    --output_dir "$RESULTS_DIR"
  echo
done

echo "All evaluations complete!"