#!/bin/bash
set -euo pipefail

MODEL_BASE="huggyllama/llama-7b"
SEED=42
CALIB_SAMPLES=256
CALIB_DATASET="wikitext2"
CALIB_BATCH_SIZE=16
PPL_BATCH_SIZE=8

SVD_RESULTS_DIR="svd_llm/results/llama7b"
SVD_BENCHMARK_DIR="svd_llm/benchmark_results"

RATIOS=("0.4" "0.6" "0.8")

ACC_DATASETS=(
  "arc_easy"
  "arc_challenge"
  "openbookqa"
  "winogrande"
  "hellaswag"
  "piqa"
  "mathqa"
)

PPL_DATASETS=("c4" "ptb" "wikitext2")

mkdir -p "${SVD_RESULTS_DIR}" "${SVD_BENCHMARK_DIR}"

for RATIO in "${RATIOS[@]}"; do
  LOG_FILE="${SVD_RESULTS_DIR}/svd_llm_llama7b_r${RATIO}_cs${CALIB_SAMPLES}.log"

  echo "=== Running SVD-LLM for ratio ${RATIO} ==="
  python svd_llm/svd_llm.py \
    --model-name "${MODEL_BASE}" \
    --ratio "${RATIO}" \
    --calib-samples "${CALIB_SAMPLES}" \
    --calib-dataset "${CALIB_DATASET}" \
    --calib-batch-size "${CALIB_BATCH_SIZE}" \
    --seed "${SEED}" \
    --output-dir-base "${SVD_RESULTS_DIR}" \
    > "${LOG_FILE}"

  MODEL_PATH="${SVD_RESULTS_DIR}/SVD_LLM_llama-7b_r${RATIO}_cs${CALIB_SAMPLES}_s${SEED}.pt"

  if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "Expected checkpoint not found: ${MODEL_PATH}"
    echo "Check log: ${LOG_FILE}"
    exit 1
  fi

  for DS in "${ACC_DATASETS[@]}"; do
    echo "=== Evaluating accuracy on ${DS} (ratio ${RATIO}) ==="
    python evaluate.py \
      --model_base "${MODEL_BASE}" \
      --model_path "${MODEL_PATH}" \
      --eval_metric "accuracy" \
      --eval_dataset "${DS}" \
      --output_dir "${SVD_BENCHMARK_DIR}"
    echo
  done

  for DS in "${PPL_DATASETS[@]}"; do
    echo "=== Evaluating perplexity on ${DS} (ratio ${RATIO}) ==="
    python evaluate.py \
      --model_base "${MODEL_BASE}" \
      --model_path "${MODEL_PATH}" \
      --eval_metric "ppl" \
      --eval_dataset "${DS}" \
      --batch_size "${PPL_BATCH_SIZE}" \
      --output_dir "${SVD_BENCHMARK_DIR}"
    echo
  done
done

echo "All SVD-LLM LLaMA-7B experiments and evaluations are complete!"
