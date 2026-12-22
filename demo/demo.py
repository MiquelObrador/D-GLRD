#!/usr/bin/env python3
"""Minimal end-to-end demo of D-GLRD on a small model.

Runs the same scripts used in the paper, with a reduced calibration budget:
  1. rank_allocator.py        dynamic rank allocation (Phase 1)
  2. D_GLRD.py                layer-isolated gradient refinement (Phase 2)
  3. evaluation/ppl_fp32.py   WikiText-2 test perplexity of the dense and the compressed model

The default budget (64 sequences of 2048 tokens, 20 epochs) takes about 10 minutes on an RTX 5090. It is smaller than
that of the paper, so its perplexities are not comparable. Use --paper-settings for the calibration budget of the paper (256 x 2048 tokens,
50 epochs). A CUDA GPU is required.

Usage: python demo/demo.py [--model TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T] [--ratio 0.6]
"""
import argparse, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T")
p.add_argument("--ratio", type=float, default=0.6, help="retained-parameter ratio")
p.add_argument("--target-hetero", type=float, default=0.15, help="heterogeneity bound h_target")
p.add_argument("--calib-samples", type=int, default=64)
p.add_argument("--seqlen", type=int, default=2048)
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--paper-settings", action="store_true", help="256 sequences of 2048 tokens and 50 epochs")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--out", default="results_demo")
p.add_argument("--dry-run", action="store_true", help="print the commands without running them")
a = p.parse_args()

alloc_samples = min(a.calib_samples, 128)
if a.paper_settings:
    a.calib_samples, a.seqlen, a.epochs, alloc_samples = 256, 2048, 50, 128

out = os.path.abspath(a.out)
name = os.path.basename(a.model)
ranks = os.path.join(out, f"ranks_{name}_r{a.ratio}.json")
suffix = "" if a.seed == 42 else f"_s{a.seed}"   # naming of D_GLRD.py
ckpt = os.path.join(out, f"dglrd_{name}_r{a.ratio}_g{a.epochs}_cb8{suffix}.pt")


def run(title, *cmd):
    print(f"\n=== {title}\n$ {' '.join(cmd)}", flush=True)
    if a.dry_run:
        return
    t = time.time()
    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
    print(f"=== {title}: {time.time() - t:.0f} s", flush=True)


if not a.dry_run:
    import torch
    if not torch.cuda.is_available():
        sys.exit("The demo needs a CUDA GPU.")
    os.makedirs(out, exist_ok=True)

run("Phase 1: dynamic rank allocation", "rank_allocator.py", "--model-name", a.model, "--ratio", str(a.ratio),
    "--target-hetero", str(a.target_hetero), "--calib-samples", str(alloc_samples), "--seqlen", str(a.seqlen),
    "--seed", str(a.seed), "--output-file", ranks)
run("Phase 2: layer-isolated gradient refinement", "D_GLRD.py", "--model-name", a.model, "--ratio", str(a.ratio),
    "--dynamic-ranks", ranks, "--calib-samples", str(a.calib_samples), "--seqlen", str(a.seqlen),
    "--mlp-chunk-seqlen", str(a.seqlen), "--gradient-epochs", str(a.epochs), "--seed", str(a.seed), "--output-dir-base", out)
res = {}
for tag, extra in (("dense", ["--loader", "dense"]), ("dglrd", ["--loader", "svd", "--model-path", ckpt])):
    f = os.path.join(out, f"ppl_{tag}.json")
    run(f"Evaluation: {tag}", "evaluation/ppl_fp32.py", "--model-base", a.model, "--datasets", "wikitext2", "--out", f, *extra)
    if not a.dry_run:
        res[tag] = json.load(open(f))["results"]["wikitext2"]["ppl_fp32"]
if res:
    print("\nWikiText-2 test perplexity (float32)")
    for k, v in res.items():
        print(f"  {k:6s} {v:.2f}")
