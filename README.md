# GLRD: Model Compression and Low-Rank Decomposition

This repository contains the implementation and experimentation framework for **GLRD** (and its variant, **GLRD Remapping**). The focus is on compressing Large Language Models (LLMs) such as LLaMA-7B and SmolLM-1.7B through structural techniques like low-rank decomposition (SVD) and quantization, while maintaining model performance.

## Pipeline Overview
- **Low-Rank Decomposition (SVD):** Specifically targeting model architectures to reduce parameter count and memory footprints footprint.
- **Remapping:** An advanced technique to adjust distributions/weights (`GLRD_remapping.py`) post-decomposition to recover and optimize performance.
- **Quantization:** Additional pathways for quantization-based compression (`quantize_llm.py`).
- **Comprehensive Benchmarking:** Integrates evaluations across standard zero-shot and perplexity benchmarks: *WikiText2, PTB, C4, ARC Challenge/Easy, HellaSwag, MathQA, OpenBookQA, PIQA, and WinoGrande*.

## Repository Structure

### Core Code
- `GLRD.py` & `GLRD_remapping.py`: Core algorithms for applying standard GLRD and GLRD with remapping.
- `svdmodels.py` & `modules.py`: Contains SVD definitions and customized module implementations for compressed models.
- `quantize_llm.py`: Script dedicated to LLM quantization processes.
- `utils.py`: General utility, layer caching, and helper functions.

### Evaluation
- `evaluate.py` / `evaluate_remapping.py`: Evaluation routines for the compressed models.
- `evaluate_uncompressed.py`: Baseline evaluation for full-precision/uncompressed models.

### Experiments & Analysis
- `run_experimentos_*.sh`: Bash scripts to automate end-to-end decomposition and evaluation for LLaMA-7B and SmolLM.
- `ablations.sh` / `ablations.md`: Ablation studies script and documentation.
- `layer_analysis.ipynb`: Jupyter notebook for deep-diving into individual layer metrics and SVD singular value distributions.

## Getting Started

1. Set up a Python environment with PyTorch, Transformers, accelerate, and standard LLM evaluation harness dependencies.
2. Clone the repository and navigate inside:
   ```bash
   git clone <repo-url>
   cd GLRD
   ```
3. Ensure that your datasets and layer caches will be stored in the root directory (the `.gitignore` is already set up to ignore `cache/`, `layer_cache/`, `results/`, etc.).

## Running Experiments

You can launch automated experiments using the provided shell scripts:

**For Baseline GLRD:**
```bash
# LLaMA-7B
bash run_experimentos_llama7b.sh

# SmolLM-1.7B
bash run_experimentos_SMOLLM.sh
```

**For GLRD with Remapping:**
```bash
# LLaMA-7B
bash run_experimentos_llama7b_remapping.sh

# SmolLM-1.7B
bash run_experimentos_SMOLLM_remapping.sh
```

## Results
Evaluation outputs, JSON metrics, and cached model layers are automatically saved to `benchmark_results/`, `results/`, and `results_remapping/` directories.
