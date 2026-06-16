# D-GLRD: Dynamic Gradient-based Low-Rank Decomposition

Official implementation of **D-GLRD**, a post-training SVD compression framework for large language models with explicit host-memory accounting.

> **D-GLRD: Low-VRAM Low-Rank Compression of Large Language Models via Layer-Isolated Gradient Refinement and Dynamic Rank Allocation**  
> *Submitted to Neurocomputing*

## Overview

D-GLRD compresses LLMs by replacing linear layers with low-rank SVD factors (A·B), eliminating the need to load the full-precision model onto GPU VRAM. The method runs in two phases:

1. **Phase 1 — Dynamic Rank Allocation** (`rank_allocator.py`): Given a global compression ratio, assigns per-layer ranks by maximising ZCA-whitened singular value energy via cubic spline proxies and SLSQP optimisation.

2. **Phase 2 — Layer-Isolated Gradient Calibration** (`D_GLRD.py`): Performs rolling layer-by-layer distillation in a "clean-state" regime, jointly optimising QKV triplets and SwiGLU (gate/up) projection pairs for non-linearity awareness.

**D-GLRD\*** (`D_GLRD_remapping.py`) extends the base method with optional 8-bit factor remapping (orthogonally adapted from Dobi-SVD), retaining more singular values within the same parameter budget.

### Key results (LLaMA-7B, RTX 4090)

| Method | Ratio | Wiki2 PPL ↓ | Avg. Acc ↑ | Acc Drop ↓ | Peak VRAM |
|--------|-------|-------------|-----------|-----------|-----------|
| SVD-LLM | 0.6 | 13.11 | 0.37 | 32.7% | 19.23 GB |
| Dobi-SVD | 0.6 | 13.54 | 0.38 | 30.9% | OOM |
| **D-GLRD** | **0.6** | **8.75** | **0.44** | **20.0%** | **2.97 GB** |
| **D-GLRD\*** | **0.6** | **6.68** | **0.51** | **7.3%** | **2.97 GB** |

All results measured on a single RTX 4090 with N=256 calibration sequences.

## Installation

```bash
conda env create -f environment.yml
conda activate dglrd
```

Or with pip:

```bash
pip install -r requirements.txt
```

> **Note:** `flash-attn` requires a CUDA-capable GPU and matching CUDA toolkit. See the [flash-attn installation guide](https://github.com/Dao-AILab/flash-attention) if you encounter build issues.

## Repository structure

```
D-GLRD/
├── D_GLRD.py               # Phase 2: Layer-Isolated Gradient Calibration
├── D_GLRD_remapping.py     # D-GLRD* variant with 8-bit factor remapping
├── rank_allocator.py       # Phase 1: Dynamic Rank Allocation (ZCA-whitened)
├── evaluate.py             # Perplexity + zero-shot accuracy evaluation
├── evaluate_remapping.py   # Evaluation for D-GLRD* checkpoints
├── evaluate_uncompressed.py# Baseline evaluation (uncompressed model)
├── calculate_average.py    # Average metrics across benchmarks
├── modules/
│   ├── modules.py          # SVDLinearLayer, FastHybridLoss, Catcher, etc.
│   └── svdmodels.py        # SVDModel loader
├── utils/
│   ├── utils.py            # Calibration data, layer utilities
│   └── quantize_llm.py     # Quantisation helpers
├── scripts/
│   ├── run_dglrd.sh            # Run D-GLRD compression
│   ├── run_dglrd_remapping.sh  # Run D-GLRD* compression
│   ├── run_and_evaluate.sh     # Compress + evaluate in one step
│   ├── run_and_evaluate_remapping.sh
│   ├── evaluate.sh             # Standalone evaluation
│   └── evaluate_remapping.sh
├── environment.yml         # Conda environment
├── requirements.txt        # Pip requirements
└── LICENSE
```

## Usage

### Step 1: Dynamic Rank Allocation (Phase 1)

Compute per-layer ranks for a target compression ratio:

```bash
python rank_allocator.py \
    --model-name meta-llama/Llama-2-7b-hf \
    --ratio 0.6 \
    --calib-samples 256 \
    --output-file ranks_llama2-7b_r0.6.json
```

Key arguments:
- `--ratio`: Global parameter budget as a fraction of the original model (e.g. `0.6` = 60% of parameters).
- `--target-hetero`: Optional heterogeneity cap (std dev of rank ratios, e.g. `0.1`).
- `--whitening-cache`: Path to cache the ZCA-whitened singular values (speeds up repeated runs).

### Step 2: Gradient Calibration (Phase 2)

```bash
bash scripts/run_dglrd.sh \
    --model-name meta-llama/Llama-2-7b-hf \
    --ratio 0.6 \
    --dynamic-ranks ranks_llama2-7b_r0.6.json \
    --gradient-epochs 50 \
    --calib-eff-batch-size 8 \
    --output-dir-base results/
```

Or without dynamic ranks (uniform rank allocation):

```bash
bash scripts/run_dglrd.sh \
    --model-name meta-llama/Llama-2-7b-hf \
    --ratio 0.6
```

### Combined run + evaluate

```bash
bash scripts/run_and_evaluate.sh \
    --model-name meta-llama/Llama-2-7b-hf \
    --ratio 0.6 \
    --dynamic-ranks ranks_llama2-7b_r0.6.json
```

### Evaluation only

```bash
bash scripts/evaluate.sh \
    --model_base meta-llama/Llama-2-7b-hf \
    --model_path results/dglrd_Llama-2-7b-hf_r0.6_g50_cb8.pt \
    --output_dir benchmark_results/evaluations
```

### D-GLRD* (8-bit factor remapping)

```bash
bash scripts/run_dglrd_remapping.sh \
    --model-name meta-llama/Llama-2-7b-hf \
    --ratio 0.6 \
    --dynamic-ranks ranks_llama2-7b_r0.6.json
```

## Supported models

D-GLRD has been evaluated on:
- LLaMA-7B, 13B, 30B (`huggyllama/llama-*`)
- LLaMA-2-7B (`meta-llama/Llama-2-7b-hf`)
- LLaMA-3.1-8B (`meta-llama/Meta-Llama-3.1-8B`)
- OPT-6.7B (`facebook/opt-6.7b`)

Any HuggingFace `AutoModelForCausalLM` model with standard transformer layer structure should work.

## Results

Calibration setup: N=256 sequences, 2048 tokens, WikiText-2 training split, seed 42, single RTX 4090.  
Superscripts: <sup>P</sup> = result from original paper (authors' hardware); <sup>M</sup> = measured in our setup.

### Memory efficiency (LLaMA-7B)

| Method | Peak VRAM | CPU RAM | Wall-time | Fits RTX 4090? |
|--------|-----------|---------|-----------|----------------|
| ASVD<sup>P</sup> | ~14–15 GB | ~20–30 GB | ~0.5h | ✓ |
| SVD-LLM<sup>M</sup> | 19.23 GB | 67.39 GB | ~1h | ✓ (CPU offload) |
| Dobi-SVD<sup>M</sup> | OOM | — | — | ✗ |
| **D-GLRD<sup>M</sup>** | **2.97 GB** | **49.93 GB** | **~4h** | **✓** |

For LLaMA-13B: 6.77 GB peak VRAM, 93.44 GB CPU RAM, ~9.5h.  
For LLaMA-30B: 8.79 GB peak VRAM, 122.38 GB CPU RAM, ~21h — feasible on a 24 GB GPU with sufficient host memory.

### LLaMA-7B

PPL ↓ on WikiText-2 (Wiki2), PTB, C4; zero-shot accuracy ↑; average accuracy drop ↓ vs. uncompressed baseline (0.55 avg. acc).

| Ratio | Method | Wiki2 | PTB | C4 | OpenB. | ARC-e | ARC-c | WinoG. | HellaS. | PIQA | MathQA | Avg. | Drop |
|-------|--------|-------|-----|-----|--------|-------|-------|--------|---------|------|--------|------|------|
| 1.0 | Baseline | 5.67 | 10.68 | 7.34 | 0.34 | 0.75 | 0.42 | 0.70 | 0.57 | 0.79 | 0.27 | 0.55 | — |
| 0.8 | ASVD<sup>P</sup> | 11.14 | 16.55 | 15.93 | 0.25 | 0.53 | 0.27 | 0.64 | 0.41 | 0.68 | 0.24 | 0.43 | 21.8% |
| 0.8 | SVD-LLM<sup>P</sup> | 7.94 | 16.22 | 15.84 | 0.22 | 0.58 | 0.29 | 0.63 | 0.43 | 0.69 | 0.24 | 0.44 | 20.0% |
| 0.8 | Dobi-SVD<sup>P</sup> | 8.54 | **14.83** | **10.01** | 0.26 | 0.59 | 0.31 | 0.66 | 0.44 | 0.70 | 0.23 | 0.46 | 16.4% |
| 0.8 | **D-GLRD<sup>M</sup>** | **7.00** | 17.05 | 12.00 | **0.29** | **0.71** | **0.36** | **0.67** | **0.49** | 0.73 | **0.26** | **0.50** | **9.1%** |
| 0.8 | Dobi-SVD\*<sup>P</sup> | 6.08 | 15.39 | **7.83** | 0.27 | 0.65 | 0.37 | 0.68 | 0.54 | 0.77 | 0.27 | 0.50 | 9.1% |
| 0.8 | **D-GLRD\*<sup>M</sup>** | **6.06** | **13.37** | 8.62 | **0.33** | **0.73** | **0.39** | **0.70** | **0.55** | **0.78** | **0.27** | **0.54** | **1.8%** |
| 0.6 | SVD-LLM<sup>P</sup> | 13.11 | 63.75 | 49.83 | 0.19 | 0.42 | 0.25 | 0.58 | 0.33 | 0.60 | 0.21 | 0.37 | 32.7% |
| 0.6 | Dobi-SVD<sup>P</sup> | 13.54 | 46.38 | 23.54 | 0.22 | 0.41 | 0.27 | 0.58 | 0.34 | 0.61 | 0.23 | 0.38 | 30.9% |
| 0.6 | SAES-SVD<sup>P</sup> | 10.42 | 45.13 | 32.79 | 0.23 | 0.50 | 0.29 | 0.62 | 0.36 | 0.65 | 0.23 | 0.41 | 25.5% |
| 0.6 | **D-GLRD<sup>M</sup>** | **8.75** | **25.75** | **20.12** | **0.23** | **0.61** | **0.31** | **0.63** | **0.41** | **0.67** | **0.24** | **0.44** | **20.0%** |
| 0.6 | Dobi-SVD\*<sup>P</sup> | 8.12 | 43.85 | 12.63 | 0.28 | 0.65 | 0.32 | 0.62 | 0.45 | 0.72 | 0.25 | 0.47 | 14.5% |
| 0.6 | **D-GLRD\*<sup>M</sup>** | **6.68** | **14.68** | **10.75** | **0.30** | **0.72** | **0.39** | **0.70** | **0.55** | **0.78** | **0.27** | **0.51** | **7.3%** |
| 0.4 | SVD-LLM<sup>P</sup> | 53.74 | >100 | >100 | 0.14 | 0.28 | 0.22 | 0.50 | 0.27 | 0.55 | 0.21 | 0.31 | 43.6% |
| 0.4 | SAES-SVD<sup>P</sup> | 22.01 | 116.83 | 93.97 | 0.16 | 0.33 | 0.25 | 0.52 | 0.30 | 0.54 | 0.23 | 0.34 | 38.2% |
| 0.4 | **D-GLRD<sup>M</sup>** | **17.50** | **77.00** | **72.50** | **0.16** | **0.39** | **0.23** | **0.57** | **0.31** | **0.58** | 0.22 | **0.35** | **36.4%** |

### LLaMA-13B

| Ratio | Method | OpenB. | ARC-e | ARC-c | WinoG. | HellaS. | PIQA | MathQA | Avg. ↑ |
|-------|--------|--------|-------|-------|--------|---------|------|--------|--------|
| 0.8 | SVD-LLM | 0.302 | 0.683 | 0.356 | 0.684 | 0.470 | 0.725 | 0.265 | 0.498 |
| 0.8 | SAES-SVD | 0.308 | 0.712 | 0.388 | 0.684 | 0.477 | 0.734 | 0.265 | 0.510 |
| 0.8 | **D-GLRD** | **0.310** | **0.730** | **0.400** | **0.702** | **0.518** | **0.759** | **0.271** | **0.527** |
| 0.6 | SVD-LLM | 0.222 | 0.521 | 0.248 | 0.639 | 0.355 | 0.637 | 0.228 | 0.407 |
| 0.6 | SAES-SVD | 0.248 | 0.543 | 0.284 | 0.654 | **0.470** | 0.631 | 0.239 | 0.438 |
| 0.6 | **D-GLRD** | **0.268** | **0.681** | **0.344** | **0.675** | 0.443 | **0.696** | **0.244** | **0.479** |

### Other model families (ratio 0.8)

| Model | Method | Wiki2 PPL ↓ | OpenB. | ARC-e | ARC-c | WinoG. | HellaS. | PIQA | MathQA | Avg. ↑ |
|-------|--------|-------------|--------|-------|-------|--------|---------|------|--------|--------|
| LLaMA-3.1-8B | SVD-LLM | 13.87 | 0.242 | 0.579 | 0.278 | 0.648 | 0.393 | 0.664 | 0.259 | 0.438 |
| LLaMA-3.1-8B | SAES-SVD | **11.49** | 0.252 | 0.593 | 0.284 | **0.658** | 0.393 | 0.671 | **0.268** | 0.446 |
| LLaMA-3.1-8B | **D-GLRD** | 12.38 | **0.258** | **0.600** | **0.307** | 0.632 | **0.422** | **0.692** | 0.253 | **0.452** |
| LLaMA-2-7B | SVD-LLM | 8.38 | 0.260 | 0.573 | 0.270 | 0.609 | 0.398 | 0.666 | 0.238 | 0.431 |
| LLaMA-2-7B | **D-GLRD** | **7.09** | **0.284** | **0.695** | **0.352** | **0.654** | **0.477** | **0.737** | **0.263** | **0.494** |

## Citation

If you use D-GLRD in your research, please cite:

```bibtex
@article{obrador2025dglrd,
  title   = {D-GLRD: Low-VRAM Low-Rank Compression of Large Language Models via Layer-Isolated Gradient Refinement and Dynamic Rank Allocation},
  author  = {Obrador-Reina, Miquel and Albiol, Alberto and Paredes, Roberto},
  journal = {Neurocomputing},
  year    = {2025},
  note    = {Under review}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
