# GLRD: Model Compression and Low-Rank Decomposition

This repository contains the implementation and experimentation framework for **GLRD** (and its variant, **GLRD Remapping**). The focus is on compressing Large Language Models (LLMs) such as LLaMA-7B, TinyLlama-1.1B, OPT-1.3B, and Pythia-1.4B through structural techniques like low-rank decomposition (SVD) and quantization, while maintaining model performance.

## Pipeline Overview
- **Low-Rank Decomposition (SVD):** Specifically targeting model architectures to reduce parameter count and memory footprint. Includes advanced memory optimizations and rolling layer-wise calibration directly in FP16 to drastically reduce VRAM requirements.
- **Remapping:** An advanced technique to adjust distributions/weights (`GLRD_remapping.py`) post-decomposition to recover and optimize performance.
- **Quantization:** Additional pathways for quantization-based compression (`utils/quantize_llm.py`).
- **Comprehensive Benchmarking:** Integrates evaluations across standard zero-shot and perplexity benchmarks: *WikiText2, PTB, C4, ARC Challenge/Easy, HellaSwag, MathQA, OpenBookQA, PIQA, and WinoGrande*.

## Repository Structure

### Core Code
- `GLRD.py` & `GLRD_remapping.py`: Core algorithms for applying standard GLRD and GLRD with remapping. Support for on-the-fly rolling calibration, SwiGLU joint-optimizations, and MSE target weight schemes.
- `modules/svdmodels.py` & `modules/modules.py`: Contains SVD definitions and customized module implementations for compressed models, including fast-hybrid block losses.
- `utils/quantize_llm.py`: Script dedicated to LLM quantization processes.
- `utils/utils.py`: General utility, layer caching, and helper functions.

### Evaluation
- `evaluate.py` / `evaluate_remapping.py`: Evaluation routines for the compressed models.
- `evaluate_uncompressed.py`: Baseline evaluation for full-precision/uncompressed models.

### Experiments & Analysis
- `scripts/`: Directory containing all Bash scripts (`run_glrd.sh`, `run_glrd_remapping.sh`, etc.) to automate end-to-end decomposition and evaluation.
- `ablations/` & `ablations.md`: Ablation studies scripts and documentation.
- `notebooks/layer_analysis.ipynb`: Jupyter notebook for deep-diving into individual layer metrics and SVD singular value distributions.

## Getting Started

1. Set up a Python environment with PyTorch, Transformers, accelerate, and standard LLM evaluation harness dependencies.
2. Clone the repository and navigate inside:
   ```bash
   git clone <repo-url>
   cd GLRD
   ```
3. Ensure that your datasets and layer caches will be stored in the root directory (the `.gitignore` is already set up to ignore `cache/`, `results/`, etc.).

## Running Experiments

You can launch automated experiments using the provided shell scripts located in the `scripts/` directory:

**For Baseline GLRD:**
```bash
bash scripts/run_glrd.sh
```

**For GLRD with Remapping:**
```bash
bash scripts/run_glrd_remapping.sh
```

## Results
Evaluation outputs, JSON metrics, and cached model layers are automatically saved to `benchmark_results/`, `ablations_benchmarks/`, and other respective results directories.
