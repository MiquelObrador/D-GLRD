# Evidence

Logs and result files of the reported experiments. Local paths and machine names were replaced; nothing else was changed.

| Folder | Content |
|---|---|
| `revision/ppl_fp32/` | float32 perplexity of every reported model (`evaluation/ppl_fp32.py`) |
| `revision/zeroshot_v030/` | zero-shot accuracy with lm-eval v0.3.0, comparison tables (`evaluation/zeroshot_v030.py`) |
| `revision/compression_logs/` | compression logs: SVD-LLM (W) and D-GLRD seeds, D-GLRD\*, LLaMA-13B, LLaMA-2, LLaMA-3.1, context length, naive allocation, uniform ranks (seeds 43, 44), alternative allocation at ratio 0.6, solver run to convergence (`converged_solver/`, ftol 1e-12), LoRA on the D-GLRD factors (`lora_dglrd_factors/`), SVD-LLM parameter update (`external_update/`), LLaMA-30B memory run (`llama30b/`), joint QKV ablation (`joint_qkv/`) |
| `revision/ablation_evals/` | accuracy (lm-eval v0.4.8) of the ablations and additional runs of the revision, including the uncompressed LLaMA-7B and TinyLlama (`uncompressed/`), the D-GLRD\* run of the first submission at ratio 0.6 (`dglrd_star_h0.10_submitted/`, 6.9% drop), D-GLRD with seeds 43 and 44, LoRA, the parameter update, non-linearity awareness and joint QKV; any perplexity in these files was computed in bfloat16 and is superseded by `ppl_fp32/` |
| `revision/layer_swap/` | test of the converged allocation at ratio 0.6: layers exchanged between the paper model (`paper`) and the converged one (`conv`). `convP2-31` is the converged model with layers 2 and 31 of the paper model, `paperC2-31` the opposite, `convP10-20` the control; `make_hybrids.py` builds them |
| `revision/energy_curve/` | rank allocation with the energy curve interpolated by a cubic spline (paper), PCHIP and linear |
| `revision/hyperparameter_sweep/` | notebook with the batch size, epochs, learning rate, scheduler and clipping sweeps on layer 15 of LLaMA-7B |
| `revision/heldout/` | held-out perplexity used to select h_target |
| `revision/layer_error.json`, `revision/throughput.json` | per-layer error and inference speed |
| `llama7b_dglrd_dr/`, `llama7b_glrd_uniform/`, `svd_llm/`, `tinyllama_ablations/` | first-submission runs and ablations; their perplexities were computed in bfloat16 and are superseded by `revision/ppl_fp32/` |

`s42`, `s43`, `s44` are calibration seeds, `r` the retained ratio and `h` the heterogeneity bound. Checksums: `sha256sum -c MANIFEST.sha256`.
