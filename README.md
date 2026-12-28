# D-GLRD: Dynamic Gradient-based Low-Rank Decomposition

Official implementation of **D-GLRD**, a post-training SVD compression framework for large language models with explicit host-memory accounting.

> **D-GLRD: Low-VRAM Low-Rank Compression of Large Language Models via Layer-Isolated Gradient Refinement and Dynamic Rank Allocation**  
> *Submitted to Neurocomputing*

## Overview

D-GLRD compresses LLMs by replacing linear layers with low-rank SVD factors (A·B), eliminating the need to load the full-precision model onto GPU VRAM. The method runs in two phases:

1. **Phase 1 — Dynamic Rank Allocation** (`rank_allocator.py`): Given a global compression ratio, assigns per-layer ranks by maximising ZCA-whitened singular value energy via cubic spline proxies and SLSQP optimisation.

2. **Phase 2 — Layer-Isolated Gradient Calibration** (`D_GLRD.py`): Performs rolling layer-by-layer distillation in a "clean-state" regime, jointly optimising QKV triplets and SwiGLU (gate/up) projection pairs for non-linearity awareness.

**D-GLRD\*** (`D_GLRD_remapping.py`) extends the base method with optional 8-bit factor remapping (orthogonally adapted from Dobi-SVD), which retains more singular values within the same budget in bytes (not in parameters).

### Key results (LLaMA-7B, retained-parameter ratio 0.6)

| Method | Wiki2 PPL ↓ | Avg. Acc ↑ | Acc Drop (%) ↓ | Peak VRAM |
|---|---|---|---|---|
| SVD-LLM (W) | 13.68 | 0.37 | 29.0±0.3 | 19.23 GB |
| Dobi-SVD<sup>C</sup> | 13.54 | 0.38 | 26.3 | – |
| SAES-SVD<sup>C</sup> | 10.42 | 0.41 | 21.1 | – |
| **D-GLRD** | 8.81 | 0.42 | 18.1±0.4 | 4.22 GB |
| **D-GLRD\*** | 7.19 | 0.48 | 7.6 | – |

<sup>C</sup> cited from the corresponding paper; the other rows are measured with N=256 calibration sequences. D-GLRD\* uses the same budget in bytes, so it holds more parameters.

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
├── evaluate_heldout.py     # Held-out perplexity used to select h_target
├── calculate_average.py    # Average metrics across benchmarks
├── lora_svd_baseline.py    # SVD + LoRA baseline (launcher: run_lora_svd_baseline.sh)
├── demo/demo.py            # End-to-end demo on a small model
├── baselines/              # Scripts of the baselines and ablations we reproduced
├── evaluation/             # float32 perplexity, lm-eval v0.3.0 accuracy, throughput, per-layer error
├── ranks/                  # Per-layer ranks used in the experiments
├── evidence/               # Logs and result files behind the reported tables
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

## Demo

Compress and evaluate TinyLlama-1.1B end to end on one CUDA GPU:

```bash
python demo/demo.py
```

The demo runs the rank allocation, the layer-isolated refinement and the WikiText-2 evaluation of the dense and the compressed model with a reduced calibration budget (64 sequences of 2048 tokens, 20 epochs). On an RTX 5090 it takes about 10 minutes, with 1.51 GB of peak VRAM and 13.5 GB of peak CPU RAM, and gives:

| TinyLlama-1.1B, ratio 0.6 | WikiText-2 PPL (float32) |
|---|---|
| Dense | 7.77 |
| D-GLRD (demo budget) | 22.70 |

These perplexities are not comparable with those of the paper, which uses a larger budget. `--paper-settings` uses the full budget (256 sequences of 2048 tokens, 50 epochs).

## Usage

### Step 1: Dynamic Rank Allocation (Phase 1)

Compute per-layer ranks for a target compression ratio:

```bash
python rank_allocator.py \
    --model-name meta-llama/Llama-2-7b-hf \
    --ratio 0.6 \
    --calib-samples 128 \
    --target-hetero 0.10 \
    --output-file ranks_llama2-7b_r0.6.json
```

Key arguments:
- `--ratio`: Global parameter budget as a fraction of the original model (e.g. `0.6` = 60% of parameters).
- `--target-hetero`: Heterogeneity bound (std dev of rank ratios). The paper uses `0.15` for LLaMA-7B and `0.10` for the other models.
- `--dobi`: Allocates under a byte budget and writes the ranks for D-GLRD\*.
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
    --dynamic-ranks ranks_llama2-7b_star_r0.6.json   # from rank_allocator.py --dobi
```

### Ranks used in the paper

`ranks/<model>[_star]_r<ratio>_h<h_target>.json` contains the per-layer ranks of the reported runs and can be passed directly to `--dynamic-ranks` (`star` = D-GLRD\*; `naive` = allocation without activation scaling). For example, `ranks/llama-7b_r0.6_h0.15.json`.

### Baselines and ablations

| Script | Experiment |
|---|---|
| `baselines/svd_llm.py` | SVD-LLM (W), adapted from the [official code](https://github.com/AIoT-MLSys-Lab/SVD-LLM) |
| `baselines/svd_llm_lowmem.py` | the same with less host memory, used for LLaMA-13B |
| `baselines/lora_factors.py` | SVD-LLM parameter update (`--stages u,vt --data alpaca`) and LoRA on the D-GLRD factors (`--init-ranks ... --stages u+vt --data calib`) |
| `baselines/svd_llm_zca.py` | SVD-LLM with symmetric (ZCA) whitening |
| `baselines/whitening_glrd.py` | Refinement initialized from the SVD-LLM factors |
| `baselines/svd_llm_byte_ranks.py`, `baselines/remap_factors.py` | 8-bit remapping without refinement |
| `baselines/naive_sv_cache.py` | Rank allocation from the unscaled singular values |
| `lora_svd_baseline.py` | Uniform-rank SVD + LoRA |

### Evaluation used in the paper

- Perplexity: `evaluation/ppl_fp32.py` (float32).
- Zero-shot accuracy of the comparison tables: `evaluation/zeroshot_v030.py`, which needs a separate environment with `lm-eval==0.3.0`.
- Zero-shot accuracy of the ablations: `scripts/evaluate.sh` (`lm-eval==0.4.8`).

The C4 evaluation expects `datasets/c4-validation.00000-of-00008.json.gz` (from [allenai/c4](https://huggingface.co/datasets/allenai/c4), `en/`).

## Supported models

D-GLRD has been evaluated on:
- LLaMA-7B, 13B, 30B (`huggyllama/llama-*`; 30B only as a feasibility test)
- LLaMA-2-7B (`meta-llama/Llama-2-7b-hf`)
- LLaMA-3.1-8B (`meta-llama/Meta-Llama-3.1-8B`)
- TinyLlama-1.1B, OPT-1.3B and Pythia-1.4B (ablations)

Any HuggingFace `AutoModelForCausalLM` model with standard transformer layer structure should work.

## Results

Calibration: 256 sequences of 2048 tokens from the WikiText-2 training split. Perplexity is computed in float32 and accuracy with lm-evaluation-harness v0.3.0, the version that reproduces the rows cited from other papers (<sup>C</sup>). In the first table, D-GLRD and SVD-LLM (W) are means of three calibration seeds.

### Compression cost (LLaMA-7B)

| Method | Peak VRAM | Peak CPU RAM | Wall-time |
|---|---|---|---|
| SVD-LLM (W) | 19.23 GB | 67.39 GB | 0.45 h |
| **D-GLRD** (ratios 0.4–0.8) | 3.85–4.60 GB | 48.91–56.01 GB | 5.1–6.0 h |

### LLaMA-7B

| Ratio | Method | Wiki2 | PTB | C4 | OpenB. | ARC-e | ARC-c | WinoG. | HellaS. | PIQA | MathQA | Avg. | Drop (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.8 | FWSVD<sup>C</sup> | 2e5 | 3e4 | 2e3 | 0.09 | 0.11 | 0.06 | 0.05 | 0.08 | 0.10 | 0.05 | 0.02 | 96.0 |
| 0.8 | ASVD<sup>C</sup> | 11.14 | 16.55 | 15.93 | 0.25 | 0.53 | 0.27 | 0.64 | 0.41 | 0.68 | 0.24 | 0.43 | 16.7 |
| 0.8 | SVD-LLM (W) | 7.87 | 19.98 | 15.96 | 0.23 | 0.56 | 0.29 | 0.62 | 0.43 | 0.69 | 0.23 | 0.44 | 15.6±0.2 |
| 0.8 | Dobi-SVD<sup>C</sup> | 8.54 | 14.83 | 10.01 | 0.26 | 0.59 | 0.31 | **0.66** | 0.44 | 0.70 | 0.23 | 0.46 | 10.8 |
| 0.8 | SAES-SVD<sup>C</sup> | 7.17 | 15.16 | 13.77 | **0.29** | **0.68** | **0.36** | 0.65 | 0.45 | **0.75** | 0.25 | 0.50 | 3.9 |
| 0.8 | **D-GLRD** | 6.96 | 16.21 | 12.16 | 0.26 | 0.63 | 0.34 | 0.64 | **0.48** | 0.72 | **0.26** | 0.48 | 7.7±0.7 |
| 0.6 | FWSVD<sup>C</sup> | 2e4 | 1e4 | 1e4 | 0.06 | 0.05 | 0.02 | 0.02 | 0.00 | 0.05 | 0.03 | 0.02 | 96.6 |
| 0.6 | ASVD<sup>C</sup> | 1e3 | 3e3 | 1e3 | 0.13 | 0.28 | 0.22 | 0.48 | 0.26 | 0.55 | 0.19 | 0.30 | 41.8 |
| 0.6 | SVD-LLM (W) | 13.68 | 60.13 | 55.65 | 0.18 | 0.41 | 0.24 | 0.57 | 0.32 | 0.61 | 0.23 | 0.37 | 29.0±0.3 |
| 0.6 | Dobi-SVD<sup>C</sup> | 13.54 | 46.38 | 23.54 | 0.22 | 0.41 | 0.27 | 0.58 | 0.34 | 0.61 | 0.23 | 0.38 | 26.3 |
| 0.6 | SAES-SVD<sup>C</sup> | 10.42 | 45.13 | 32.79 | **0.23** | 0.50 | **0.29** | **0.62** | 0.36 | 0.65 | 0.23 | 0.41 | 21.1 |
| 0.6 | **D-GLRD** | 8.81 | 25.90 | 20.94 | 0.22 | **0.54** | **0.29** | **0.62** | **0.40** | **0.67** | **0.24** | 0.42 | 18.1±0.4 |
| 0.4 | FWSVD<sup>C</sup> | 3e4 | 2e4 | 2e4 | 0.06 | 0.01 | 0.00 | 0.00 | 0.01 | 0.01 | 0.00 | 0.01 | 97.8 |
| 0.4 | ASVD<sup>C</sup> | 6e4 | 4e4 | 4e4 | 0.12 | 0.26 | 0.21 | 0.49 | 0.26 | 0.53 | 0.18 | 0.29 | 43.8 |
| 0.4 | SVD-LLM (W) | 69.67 | 329.23 | 386.32 | 0.14 | 0.28 | 0.21 | 0.51 | 0.27 | 0.55 | 0.21 | 0.31 | 39.8±0.6 |
| 0.4 | Dobi-SVD<sup>C</sup> | 46.18 | 2e2 | 2e2 | 0.15 | 0.31 | 0.20 | 0.52 | 0.28 | 0.54 | 0.22 | 0.32 | 38.0 |
| 0.4 | SAES-SVD<sup>C</sup> | 22.01 | 116.83 | 93.97 | **0.16** | 0.33 | **0.25** | 0.52 | 0.30 | 0.54 | **0.23** | 0.34 | 34.1 |
| 0.4 | **D-GLRD** | 17.71 | 79.39 | 73.70 | 0.15 | **0.36** | 0.22 | **0.55** | **0.31** | **0.58** | 0.22 | 0.34 | 34.1±0.4 |

### LLaMA-7B with 8-bit remapping (budget in bytes)

| Ratio | Method | Wiki2 | PTB | C4 | OpenB. | ARC-e | ARC-c | WinoG. | HellaS. | PIQA | MathQA | Avg. | Drop (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.8 | Dobi-SVD*<sup>C</sup> | 6.08 | 15.39 | 7.83 | 0.27 | **0.65** | **0.37** | **0.68** | **0.54** | **0.77** | **0.27** | 0.51 | 1.7 |
| 0.8 | **D-GLRD\*** | 6.14 | 12.63 | 8.58 | **0.29** | 0.64 | **0.37** | 0.67 | **0.54** | **0.77** | 0.26 | 0.51 | 2.2 |
| 0.6 | Dobi-SVD*<sup>C</sup> | 8.12 | 43.85 | 12.63 | **0.28** | **0.65** | 0.32 | 0.62 | 0.45 | 0.72 | 0.25 | 0.47 | 8.9 |
| 0.6 | **D-GLRD\*** | 7.19 | 15.51 | 12.04 | 0.25 | 0.63 | **0.34** | **0.65** | **0.49** | **0.73** | **0.26** | 0.48 | 7.6 |
| 0.4 | Dobi-SVD*<sup>C</sup> | 9.95 | 67.62 | 17.94 | **0.23** | **0.52** | 0.24 | 0.56 | 0.38 | **0.65** | **0.23** | 0.40 | 22.2 |
| 0.4 | **D-GLRD\*** | 9.73 | 29.74 | 24.71 | 0.21 | **0.52** | **0.28** | **0.60** | **0.39** | **0.65** | **0.23** | 0.41 | 20.7 |

### LLaMA-13B

| Ratio | Method | Wiki2 | PTB | C4 | OpenB. | ARC-e | ARC-c | WinoG. | HellaS. | PIQA | MathQA | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 | Baseline | 5.09 | 9.60 | 6.80 | 0.306 | 0.745 | 0.442 | 0.710 | 0.591 | 0.788 | 0.282 | 0.552 |
| 0.8 | SVD-LLM<sup>C</sup> | -- | -- | -- | 0.302 | 0.683 | 0.356 | 0.684 | 0.470 | 0.725 | 0.265 | 0.498 |
| 0.8 | SAES-SVD<sup>C</sup> | -- | -- | -- | **0.308** | **0.712** | **0.388** | 0.684 | 0.477 | 0.734 | 0.265 | **0.510** |
| 0.8 | **D-GLRD** | 6.18 | 14.02 | 10.59 | 0.288 | 0.681 | 0.373 | **0.688** | **0.511** | **0.756** | **0.266** | 0.509 |
| 0.6 | SVD-LLM<sup>C</sup> | -- | -- | -- | 0.222 | 0.521 | 0.248 | 0.639 | 0.355 | 0.637 | 0.228 | 0.407 |
| 0.6 | SAES-SVD<sup>C</sup> | -- | -- | -- | **0.248** | 0.543 | 0.284 | **0.654** | **0.470** | 0.631 | 0.239 | 0.438 |
| 0.6 | **D-GLRD** | 7.50 | 20.29 | 16.74 | 0.236 | **0.617** | **0.326** | 0.649 | 0.438 | **0.693** | **0.245** | **0.458** |

### Other models (ratio 0.8)

| Model | Method | Wiki2 | OpenB. | ARC-e | ARC-c | WinoG. | HellaS. | PIQA | MathQA | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| LLaMA-3.1-8B | Baseline | 6.24 | 0.334 | 0.816 | 0.511 | 0.737 | 0.600 | 0.802 | 0.394 | 0.599 |
| LLaMA-3.1-8B | SVD-LLM (W) | 14.67 | 0.224 | 0.526 | 0.258 | 0.603 | 0.375 | 0.650 | 0.246 | 0.412 |
| LLaMA-3.1-8B | SAES-SVD<sup>C</sup> | 11.49 | 0.252 | 0.593 | 0.284 | 0.658 | 0.393 | 0.671 | 0.268 | 0.446 |
| LLaMA-3.1-8B | **D-GLRD** | **12.35** | **0.256** | **0.602** | **0.308** | **0.631** | **0.423** | **0.695** | **0.252** | **0.452** |
| LLaMA-2-7B | Baseline | 5.47 | 0.318 | 0.694 | 0.400 | 0.672 | 0.567 | 0.786 | 0.277 | 0.530 |
| LLaMA-2-7B | SVD-LLM (W) | 8.36 | 0.236 | 0.521 | 0.253 | 0.594 | 0.398 | 0.666 | 0.237 | 0.415 |
| LLaMA-2-7B | **D-GLRD** | **7.07** | **0.266** | **0.614** | **0.336** | **0.642** | **0.474** | **0.730** | **0.261** | **0.475** |

## Citation

If you use D-GLRD in your research, please cite:

```bibtex
@article{obrador2026dglrd,
  title   = {D-GLRD: Low-VRAM Low-Rank Compression of Large Language Models via Layer-Isolated Gradient Refinement and Dynamic Rank Allocation},
  author  = {Obrador-Reina, Miquel and Albiol, Alberto and Paredes, Roberto},
  journal = {Neurocomputing},
  year    = {2026},
  note    = {Under review}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details. `baselines/svd_llm.py`, `baselines/svd_llm_lowmem.py` and `baselines/svd_llm_zca.py` are adapted from SVD-LLM and distributed under its Apache License 2.0 ([baselines/LICENSE-SVD-LLM](baselines/LICENSE-SVD-LLM)).
