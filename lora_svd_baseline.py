#!/usr/bin/env python3
"""
SVD + LoRA Baseline for NeurIPS Paper
======================================
Pipeline:
  1. Load LLaMA-7B in bfloat16
  2. Apply weight-only truncated SVD (ratio=0.6) to all linear projections
  3. Freeze SVD factors; attach LoRA adapters matching GLRD's trainable param budget
  4. Train 50 epochs on 256 wikitext-2 sequences (len=2048) with AdamW + cosine LR
  5. Evaluate PPL on wikitext-2/PTB/C4 and zero-shot accuracy on 7 benchmarks

Usage:
  python lora_svd_baseline.py --model-name huggyllama/llama-7b [--output-dir results_lora]
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import gc
import math
import random
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="SVD+LoRA Baseline (NeurIPS)")
parser.add_argument("--model-name",    type=str, default="huggyllama/llama-7b")
parser.add_argument("--ratio",         type=float, default=0.6)
parser.add_argument("--seqlen",        type=int,   default=2048)
parser.add_argument("--nsamples",      type=int,   default=256)
parser.add_argument("--seed",          type=int,   default=42)
parser.add_argument("--epochs",        type=int,   default=50)
parser.add_argument("--micro-batch",   type=int,   default=1,  dest="micro_batch", help="micro-batch per grad step")
parser.add_argument("--eff-batch",     type=int,   default=8,  dest="eff_batch", help="effective batch (grad accum)")
parser.add_argument("--lr",            type=float, default=5e-4)
parser.add_argument("--lr-min",        type=float, default=1e-6)
parser.add_argument("--grad-clip",     type=float, default=5.0)
parser.add_argument("--lora-alpha-multiplier", type=float, default=2.0,
                    help="alpha = lora_alpha_multiplier * lora_r")
parser.add_argument("--output-dir",   type=str,   default="results_lora", dest="output_dir")
parser.add_argument("--save-model",   action="store_true", dest="save_model")
parser.add_argument("--skip-eval",    action="store_true", dest="skip_eval")
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda")
ACCUM_STEPS = max(1, args.eff_batch // args.micro_batch)  # e.g. 8 // 1 = 8

print("=" * 70)
print("SVD + LoRA Baseline  —  NeurIPS Rebuttal")
print("=" * 70)
print(f"  Model          : {args.model_name}")
print(f"  SVD ratio      : {args.ratio}")
print(f"  nsamples       : {args.nsamples}  seqlen={args.seqlen}  seed={args.seed}")
print(f"  Epochs         : {args.epochs}")
print(f"  Micro-batch    : {args.micro_batch}  eff-batch={args.eff_batch}  (accum={ACCUM_STEPS})")
print(f"  LR             : {args.lr} → {args.lr_min}  (cosine)")
print(f"  Grad clip      : {args.grad_clip}")
print("=" * 70)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_truncate(in_features, out_features, ratio, rank_step=32):
    """Exact formula from utils/utils.py:get_truncate."""
    r = round(in_features * out_features * ratio / (in_features + out_features)) + (rank_step // 2)
    return max(1, r // rank_step * rank_step)


def replace_module(root, full_name, new_mod):
    parts = full_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


# ---------------------------------------------------------------------------
# SVD Linear Layer  (frozen A and B factors)
# ---------------------------------------------------------------------------
class SVDLinear(nn.Module):
    """
    Implements W ≈ A @ B  where
        B = sqrt(S[:r]) @ VT[:r,:]   shape (r, in)
        A = U[:, :r] @ sqrt(S[:r])   shape (out, r)
    Both factors are frozen (requires_grad=False).
    """
    def __init__(self, A: torch.Tensor, B: torch.Tensor, bias=None):
        super().__init__()
        self.A = nn.Parameter(A, requires_grad=False)   # (out, r)
        self.B = nn.Parameter(B, requires_grad=False)   # (r, in)
        self.bias = nn.Parameter(bias, requires_grad=False) if bias is not None else None

    @property
    def in_features(self):  return self.B.shape[1]
    @property
    def out_features(self): return self.A.shape[0]
    @property
    def rank(self):         return self.B.shape[0]

    def forward(self, x):
        out = x @ self.B.T @ self.A.T
        if self.bias is not None:
            out = out + self.bias
        return out


# ---------------------------------------------------------------------------
# LoRA adapter wrapping an SVDLinear
# ---------------------------------------------------------------------------
class LoRAOverSVD(nn.Module):
    """
    y = SVDLinear(x) + (alpha/r) * lora_B(lora_A(x))
    lora_A: (in, r)  initialized N(0, 1/r)
    lora_B: (r, out) initialized 0
    """
    def __init__(self, svd_layer: SVDLinear, lora_r: int, lora_alpha: float):
        super().__init__()
        self.svd = svd_layer
        self.r = lora_r
        self.scale = lora_alpha / lora_r
        in_f  = svd_layer.in_features
        out_f = svd_layer.out_features
        self.lora_A = nn.Parameter(torch.randn(lora_r, in_f)  / math.sqrt(lora_r))
        self.lora_B = nn.Parameter(torch.zeros(out_f, lora_r))

    def forward(self, x):
        base = self.svd(x)
        lora = self.scale * (x @ self.lora_A.T @ self.lora_B.T)
        return base + lora


# ---------------------------------------------------------------------------
# Step 1 — Data Preparation
# ---------------------------------------------------------------------------
print("\n[1/5] Loading calibration data (WikiText-2, seed=42) ...")
from datasets import load_dataset

random.seed(args.seed)  # force seed=42 before sampling
tokenizer = AutoTokenizer.from_pretrained(args.model_name)
raw = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
text_data = "\n\n".join(raw["text"])

all_ids = []
for _ in range(args.nsamples):
    while True:
        i = random.randint(0, len(text_data) - args.seqlen * 10 - 1)
        enc = tokenizer(text_data[i: i + args.seqlen * 10], return_tensors="pt")
        if enc.input_ids.shape[1] >= args.seqlen:
            all_ids.append(enc.input_ids[:, :args.seqlen])
            break

# Shape: (nsamples, seqlen)
calib_ids = torch.cat(all_ids, dim=0)  # (256, 2048)
print(f"   Calibration set: {calib_ids.shape}  tokens={calib_ids.numel():,}")

# ---------------------------------------------------------------------------
# Step 2 — Model Initialization + SVD Compression
# ---------------------------------------------------------------------------
print("\n[2/5] Loading LLaMA-7B in bfloat16 ...")
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.bfloat16)
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

og_params = sum(p.numel() for p in model.parameters())
print(f"   Params before SVD: {og_params/1e6:.1f}M")

print(f"\n[2/5] Applying weight-only truncated SVD (ratio={args.ratio}) ...")
svd_layers_info = {}   # name -> {'svd': SVDLinear, 'rank': r}

modules_to_compress = [
    (name, module)
    for name, module in model.named_modules()
    if isinstance(module, nn.Linear) and name != "lm_head"
]

for name, module in tqdm(modules_to_compress, desc="SVD compression"):
    W = module.weight.data.float()        # (out, in)
    b = module.bias.data.clone() if module.bias is not None else None
    out_f, in_f = W.shape

    r = get_truncate(in_f, out_f, args.ratio)

    # Eq. 1-3 from GLRD:  W = U S VT  →  A = U S^0.5,  B = S^0.5 VT
    U, S, VT = torch.linalg.svd(W, full_matrices=False)
    s_sqrt = torch.sqrt(S[:r])
    A = (U[:, :r] * s_sqrt).to(torch.bfloat16)         # (out, r)
    B = (VT[:r, :] * s_sqrt.unsqueeze(1)).to(torch.bfloat16)  # (r, in)

    bias_bf = b.to(torch.bfloat16) if b is not None else None
    svd_mod = SVDLinear(A, B, bias_bf)
    replace_module(model, name, svd_mod)

    svd_layers_info[name] = {"rank": r, "in_f": in_f, "out_f": out_f}

    del W, U, S, VT, A, B
    gc.collect()

torch.cuda.empty_cache()
svd_params = sum(p.numel() for p in model.parameters())
print(f"   Params after  SVD: {svd_params/1e6:.1f}M  (ratio={svd_params/og_params:.3f})")

# ---------------------------------------------------------------------------
# Step 3 — LoRA Rank Selection matching GLRD trainable budget
# ---------------------------------------------------------------------------
# GLRD optimises the A and B SVD factors directly.
# Trainable params per layer in GLRD = r*(out+in)  (same shape as the two factors).
# LoRA injects lora_A (r_L x in) + lora_B (out x r_L) = r_L*(in+out).
# Setting r_L == r_SVD matches GLRD's per-layer trainable budget exactly.
# We use a single representative rank (base_rank) per the uniform-ratio recipe.

# Compute average SVD rank across all compressed layers to set LoRA rank.
all_svd_ranks = [v["rank"] for v in svd_layers_info.values()]
lora_r = int(round(np.mean(all_svd_ranks)))
# Snap to nearest 16 for efficiency
lora_r = max(1, round(lora_r / 16) * 16)
lora_alpha = args.lora_alpha_multiplier * lora_r

print(f"\n[3/5] Injecting LoRA adapters (r={lora_r}, alpha={lora_alpha:.0f}) ...")

lora_modules = {}
for name, info in tqdm(svd_layers_info.items(), desc="Injecting LoRA"):
    svd_mod = model.get_submodule(name)
    lora_mod = LoRAOverSVD(svd_mod, lora_r, lora_alpha)
    replace_module(model, name, lora_mod)
    lora_modules[name] = lora_mod

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params     = sum(p.numel() for p in model.parameters())
glrd_budget      = sum(info["rank"] * (info["in_f"] + info["out_f"]) for info in svd_layers_info.values())
print(f"   LoRA trainable params : {trainable_params/1e6:.2f}M")
print(f"   GLRD factor budget    : {glrd_budget/1e6:.2f}M")
print(f"   Budget ratio          : {trainable_params/glrd_budget:.3f}x  (target ≈ 1.0)")

# ---------------------------------------------------------------------------
# Step 4 — Training Loop
# ---------------------------------------------------------------------------
print(f"\n[4/5] Training LoRA adapters ({args.epochs} epochs) ...")

model.to(DEVICE)
model.train()

# Only LoRA parameters get gradients
trainable = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr_min)

n = calib_ids.shape[0]   # 256
loss_fn = nn.CrossEntropyLoss()

wall_start = time.perf_counter()
torch.cuda.reset_peak_memory_stats()

for epoch in range(1, args.epochs + 1):
    perm = torch.randperm(n)
    epoch_loss = 0.0
    n_steps = 0

    optimizer.zero_grad(set_to_none=True)
    grad_accum_count = 0

    for step_idx, sample_idx in enumerate(perm):
        ids = calib_ids[sample_idx].unsqueeze(0).to(DEVICE)   # (1, seqlen)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, use_cache=False).logits   # (1, seqlen, vocab)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = ids[:, 1:].contiguous()
            loss = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            loss = loss / ACCUM_STEPS

        loss.backward()
        grad_accum_count += 1
        epoch_loss += loss.item() * ACCUM_STEPS

        if grad_accum_count == ACCUM_STEPS or step_idx == n - 1:
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=args.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            grad_accum_count = 0
            n_steps += 1

    scheduler.step()
    avg_loss = epoch_loss / n
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1024**3
    elapsed_min  = (time.perf_counter() - wall_start) / 60
    print(f"  Epoch {epoch:3d}/{args.epochs}  loss={avg_loss:.4f}  "
          f"lr={scheduler.get_last_lr()[0]:.2e}  "
          f"peak_VRAM={peak_vram_gb:.2f}GB  elapsed={elapsed_min:.1f}min")

wall_total = time.perf_counter() - wall_start
peak_vram_final = torch.cuda.max_memory_allocated() / 1024**3

print(f"\n  Training complete.")
print(f"  Wall-clock time : {wall_total/3600:.2f}h  ({wall_total:.0f}s)")
print(f"  Peak VRAM       : {peak_vram_final:.2f} GB")

# Merge LoRA into frozen factors for clean evaluation
model.eval()
with torch.no_grad():
    for name, lora_mod in lora_modules.items():
        # Reconstruct merged weight: W_merged = A @ B + scale * lora_B @ lora_A
        W_svd    = lora_mod.svd.A @ lora_mod.svd.B                                      # (out, in)
        W_lora   = lora_mod.scale * (lora_mod.lora_B @ lora_mod.lora_A)                  # (out, in)
        W_merged = (W_svd + W_lora).to(torch.bfloat16)
        bias     = lora_mod.svd.bias

        # Replace with plain SVDLinear using merged weight as single-factor (r=min(out,in))
        # Simpler: replace with a standard nn.Linear
        merged_linear = nn.Linear(W_merged.shape[1], W_merged.shape[0],
                                  bias=(bias is not None), device=DEVICE, dtype=torch.bfloat16)
        merged_linear.weight.data.copy_(W_merged)
        if bias is not None:
            merged_linear.bias.data.copy_(bias.to(torch.bfloat16))
        replace_module(model, name, merged_linear)

model.bfloat16().eval()

if args.save_model:
    save_path = os.path.join(args.output_dir, f"lora_svd_{args.model_name.split('/')[-1]}_r{args.ratio}.pt")
    torch.save(model.state_dict(), save_path)
    print(f"  Model saved to {save_path}")

# ---------------------------------------------------------------------------
# Step 5 — Evaluation
# ---------------------------------------------------------------------------
if args.skip_eval:
    print("\n[5/5] Evaluation skipped (--skip-eval).")
    sys.exit(0)

print("\n[5/5] Evaluating ...")

# ------ PPL helper --------------------------------------------------------
from utils.utils import load_eval_tokenized_dataset

def evaluate_ppl(m, dataset_name, batch_size=4):
    loader = load_eval_tokenized_dataset(tokenizer, dataset_name, args.seqlen, batch_size)
    m.eval()
    nlls = []
    loss_fn_eval = nn.CrossEntropyLoss(reduction="none")
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"PPL {dataset_name}", leave=False):
            batch = batch.to(DEVICE)
            logits = m(input_ids=batch, use_cache=False).logits
            if not torch.isfinite(logits).all():
                continue
            sl = logits[:, :-1, :].contiguous()
            lb = batch[:, 1:].contiguous()
            loss = loss_fn_eval(sl.view(-1, sl.size(-1)), lb.view(-1))
            nlls.append(loss.cpu())
    ppl = torch.exp(torch.cat(nlls).mean()).item()
    return ppl

print("\n--- Perplexity Results ---")
ppl_wiki = evaluate_ppl(model, "wikitext-2-raw-v1")
print(f"  WikiText-2 PPL : {ppl_wiki:.2f}")

ppl_ptb = evaluate_ppl(model, "ptb")
print(f"  PTB        PPL : {ppl_ptb:.2f}")

ppl_c4 = evaluate_ppl(model, "c4")
print(f"  C4         PPL : {ppl_c4:.2f}")

# ------ Zero-shot accuracy ------------------------------------------------
print("\n--- Zero-Shot Accuracy Results ---")
ZS_TASKS = ["openbookqa", "arc_easy", "arc_challenge", "winogrande", "hellaswag", "piqa", "mathqa"]
task_scores = {}

try:
    from lm_eval.models.huggingface import HFLM
    from lm_eval import evaluator as lm_evaluator

    hflm = HFLM(pretrained=model, tokenizer=tokenizer)

    for task in ZS_TASKS:
        try:
            res = lm_evaluator.simple_evaluate(model=hflm, tasks=[task])
            r = res["results"][task]
            # Extract primary metric
            acc = (r.get("acc,none") or r.get("acc_norm,none") or
                   r.get("acc") or r.get("acc_norm") or 0.0)
            task_scores[task] = float(acc)
            print(f"  {task:20s} : {acc*100:.2f}%")
        except RuntimeError as e:
            print(f"  {task:20s} : SKIPPED ({e})")
            task_scores[task] = None
        except Exception as e:
            print(f"  {task:20s} : ERROR   ({e})")
            task_scores[task] = None

    valid = [v for v in task_scores.values() if v is not None]
    avg_acc = np.mean(valid) if valid else 0.0
    print(f"  {'Average':20s} : {avg_acc*100:.2f}%  ({len(valid)}/{len(ZS_TASKS)} tasks)")

except ImportError:
    print("  lm_eval not installed — skipping zero-shot evaluation.")
    avg_acc = None

# ---------------------------------------------------------------------------
# Final Summary (copy-paste ready for NeurIPS rebuttal table)
# ---------------------------------------------------------------------------
print("\n")
print("=" * 70)
print("RESULTS SUMMARY  —  SVD+LoRA Baseline  (NeurIPS Table)")
print("=" * 70)
print(f"  Model                    : {args.model_name}")
print(f"  SVD Ratio                : {args.ratio}")
print(f"  LoRA rank / alpha        : {lora_r} / {lora_alpha:.0f}")
print(f"  Trainable params (LoRA)  : {trainable_params/1e6:.2f}M")
print(f"  GLRD factor budget       : {glrd_budget/1e6:.2f}M")
print(f"  Training epochs          : {args.epochs}")
print(f"  Effective batch size     : {args.eff_batch}")
print(f"  Peak VRAM                : {peak_vram_final:.2f} GB")
print(f"  Wall-clock time          : {wall_total/3600:.2f}h")
print(f"  WikiText-2 PPL           : {ppl_wiki:.2f}")
print(f"  PTB PPL                  : {ppl_ptb:.2f}")
print(f"  C4 PPL                   : {ppl_c4:.2f}")
if avg_acc is not None:
    for task, sc in task_scores.items():
        val = f"{sc*100:.2f}%" if sc is not None else "N/A"
        print(f"  {task:25s}: {val}")
    print(f"  Avg Zero-Shot Accuracy   : {avg_acc*100:.2f}%")
print("=" * 70)

# Save JSON
import json
results = {
    "model": args.model_name,
    "svd_ratio": args.ratio,
    "lora_r": lora_r,
    "lora_alpha": lora_alpha,
    "trainable_params_M": trainable_params / 1e6,
    "glrd_budget_M": glrd_budget / 1e6,
    "epochs": args.epochs,
    "eff_batch": args.eff_batch,
    "peak_vram_gb": peak_vram_final,
    "wall_time_h": wall_total / 3600,
    "ppl_wikitext2": ppl_wiki,
    "ppl_ptb": ppl_ptb,
    "ppl_c4": ppl_c4,
    "zeroshot": task_scores,
    "avg_zeroshot_acc": float(avg_acc) if avg_acc is not None else None,
}
out_json = os.path.join(args.output_dir, f"lora_svd_results_r{args.ratio}.json")
with open(out_json, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n  Results saved → {out_json}")
