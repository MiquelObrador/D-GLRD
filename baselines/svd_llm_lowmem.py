# Adapted from SVD-LLM (https://github.com/AIoT-MLSys-Lab/SVD-LLM, Apache License 2.0; see LICENSE-SVD-LLM), like svd_llm.py.
# Low-memory variant of svd_llm.py (for LLaMA-13B): each covariance is factorized just before the SVD of its matrix.
import sys
import os

# Add parent directory to path so imports work when running as script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils.utils import (replace_module_by_name, get_calib_train_data,
                   get_truncate, get_unique_path)
from modules.modules import SVDLinearLayer
from tqdm import tqdm
import argparse
import gc # --- CHANGE: Import garbage collector
import time
import resource

start_time = time.time()

def find_layers(module, layers=[nn.Conv2d, nn.Linear], name=''):
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res

# --- Argument Parsing ---
parser = argparse.ArgumentParser(description="Compress a Hugging Face model using GSVD.")
parser.add_argument('--model-name', type=str, default="huggyllama/llama-7b",
                    help='Hugging Face model identifier (default: huggyllama/llama-7b)')
parser.add_argument('--ratio', type=float, default=0.6,
                    help='Compression ratio target for SVD (default: 0.6)')
parser.add_argument('--seqlen', type=int, default=None,
                    help='Sequence length for calibration (default: model max position embeddings)')
parser.add_argument('--calib-samples', type=int, default=256,
                    help='Number of calibration samples from WikiText (default: 256)')
parser.add_argument('--calib-dataset', type=str, default="wikitext2",
                    help='Calibration dataset to use (default: wikitext2)')
parser.add_argument('--calib-batch-size', type=int, default=8,
                    help='Batch size for calibration (default: 8)')
parser.add_argument('--output-dir-base', type=str, default="results",
                    help='Base directory to save results (default: results)')
parser.add_argument('--seed', type=int, default=42,
                    help='Random seed for reproducibility (default: 42)')

parser.add_argument('--extra-ratio', type=float, default=None,
                    help='Second ratio saved from the same calibration statistics and SVD')

parser.add_argument('--cov-path', type=str, default=None, help='File to save the covariances to, or to load them from if it exists')

args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# Use arguments parsed from CLI
model_name = args.model_name
RATIO = args.ratio
CALIB_SAMPLES = args.calib_samples
CALIB_DATASET = args.calib_dataset
CALIB_BATCH_SIZE = args.calib_batch_size
OUTPUT_DIR_BASE = args.output_dir_base
SEED = args.seed
# Create output directory if it doesn't exist
if not os.path.exists(f"{OUTPUT_DIR_BASE}"):
    os.makedirs(f"{OUTPUT_DIR_BASE}")
    
# Set seed for reproducibility and deterministic results
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)  # For multi-GPU setups
torch.backends.cudnn.enabled = True
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print(f"--- Configurations ---")
# ... (rest of config printing is unchanged)
print(f"Model Name: {model_name}")
print(f"Compression Ratio: {RATIO}")
print(f"Calibration Samples: {CALIB_SAMPLES}")
print(f"Calibration Dataset: {CALIB_DATASET}")
print(f"Calibration Batch Size: {CALIB_BATCH_SIZE}")
print(f"Output Directory Base: {OUTPUT_DIR_BASE}")
print(f"Seed: {SEED}")

print(f"Loading model: {model_name}...")
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)
tokenizer = AutoTokenizer.from_pretrained(model_name)
print("Model loaded.")

og_num_params = sum(p.numel() for p in model.parameters())
print("Number of parameters before GSVD compression:", og_num_params)

if args.seqlen is not None:
    SEQLEN = args.seqlen
elif hasattr(model.config, 'max_position_embeddings'):
    SEQLEN = model.config.max_position_embeddings
else:
    SEQLEN = 2048
print(f"Sequence Length: {SEQLEN}")

print("Loading calibration data...")
calib_data = get_calib_train_data(name=CALIB_DATASET,
                                  tokenizer=tokenizer,
                                  seqlen=SEQLEN,
                                  batch_size=CALIB_BATCH_SIZE,
                                  nsamples=CALIB_SAMPLES,
                                  seed=SEED)
print("Calibration data loaded.")

model.to(DEVICE)

if "llama" in model_name.lower() or "mistral" in model_name.lower() or "vicuna" in model_name.lower():
    layers = model.model.layers
elif "opt" in model_name.lower():
    layers = model.model.decoder.layers
elif "pythia" in model_name.lower():
    layers = model.gpt_neox.layers

print("Start obtaining the whitening matrix...")

def hook(module, input, output):
    inp = input[0].detach().float()
    if inp.dim() == 2:
        inp = inp.unsqueeze(0)
    module.raw_scaling_diag_matrix += torch.sum(torch.matmul(inp.transpose(1, 2), inp), dim=0).to("cpu")
    del inp
    torch.cuda.empty_cache()  # --- CHANGE: Clear cache after each hook call
    
for name, module in model.named_modules():
    if isinstance(module, nn.Linear) and "lm_head" not in name:
        module.raw_scaling_diag_matrix = 0
        module.register_forward_hook(hook)
        
if args.cov_path and os.path.exists(args.cov_path):
    calib_data = []
with torch.no_grad():
    for batch in tqdm(calib_data, desc="Calculating whitening matrix"):
        inputs = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        outputs = model(inputs, attention_mask=attention_mask, use_cache=False)
        
for name, module in model.named_modules():
    if isinstance(module, nn.Linear):
        module._forward_hooks.clear()  # Clear hooks to free memory
        
torch.cuda.empty_cache()  # --- CHANGE: Clear cache after calculating whitening matrix
model.to("cpu")  # Move model back to CPU to save memory

for i in range(len(layers)):
    subset = find_layers(layers[i])
    for name in subset:
        if torch.is_tensor(subset[name].raw_scaling_diag_matrix):
            subset[name].raw_scaling_diag_matrix = subset[name].raw_scaling_diag_matrix.cpu()
        
if args.cov_path:
    mods = {n: m for n, m in model.named_modules() if hasattr(m, 'raw_scaling_diag_matrix')}
    if os.path.exists(args.cov_path):
        for n, c in torch.load(args.cov_path, map_location='cpu', mmap=True).items():
            mods[n].raw_scaling_diag_matrix = c
        print("Covariances loaded")
    else:
        torch.save({n: m.raw_scaling_diag_matrix for n, m in mods.items()}, args.cov_path + '.tmp')
        os.rename(args.cov_path + '.tmp', args.cov_path)
        print("Covariances saved", flush=True)

def cholesky_factor(module, name):
    # As in svd_llm.py (jitter 1e-6 only if the matrix is not positive definite). If the factor cannot be
    # inverted, the jitter is multiplied by 10 until it can; every such case is printed.
    raw = module.raw_scaling_diag_matrix.double().to(DEVICE)
    module.raw_scaling_diag_matrix = None
    del module.raw_scaling_diag_matrix
    try:
        L = torch.linalg.cholesky(raw)
        return L, torch.linalg.inv(L)
    except Exception:
        print("Warning: eigen scaling_diag_matrix is not positive!")
    eigenvalues = torch.linalg.eigvalsh(raw)
    low, high = eigenvalues[0].item(), eigenvalues[-1].item()
    eye = torch.eye(raw.shape[0], dtype=raw.dtype, device=DEVICE)
    jitter = 1e-6
    while True:
        try:
            L = torch.linalg.cholesky(raw + (jitter - low) * eye)
            inv = torch.linalg.inv(L)
            if torch.isfinite(inv).all():
                print(f"REG {name}: jitter {jitter:.0e}, eigenvalues of the covariance {low:.4e} .. {high:.4e}", flush=True)
                return L, inv
        except Exception:
            pass
        jitter *= 10

print("Start SVD decomposition after whitening...")
extra = {}

for name, module in tqdm(model.named_modules(), desc="SVD Decomposition", total=len(list(model.named_modules()))):
    if isinstance(module, nn.Linear) and hasattr(module, 'raw_scaling_diag_matrix'):
        W = module.weight.data.float().to(DEVICE)
        b = module.bias.data.float().to(DEVICE) if module.bias is not None else None
        dtype = W.dtype
        scaling_diag_matrix, scaling_matrix_inv = cholesky_factor(module, name)

        scaling_diag_matrix = scaling_diag_matrix.float()
        scaling_matrix_inv = scaling_matrix_inv.float()
        
        W_scale = torch.matmul(W, scaling_diag_matrix)
        
        U, S, VT = torch.linalg.svd(W_scale, full_matrices=False)
        
        if args.extra_ratio is not None:
            k = get_truncate(in_features=W.shape[0], out_features=W.shape[1], ratio=args.extra_ratio)
            sq = torch.sqrt(torch.diag(S[:k]))
            extra[name] = (torch.matmul(sq, torch.matmul(VT[:k, :], scaling_matrix_inv)).cpu().to(dtype),
                           torch.matmul(U[:, :k], sq).cpu().to(dtype), b)
            del sq

        num_s_after_trunc = get_truncate(in_features=W.shape[0],
                                         out_features=W.shape[1],
                                         ratio=RATIO)
        
        truc_s = S[:num_s_after_trunc]
        truc_u = U[:, :num_s_after_trunc]
        truc_v = torch.matmul(VT[:num_s_after_trunc, :], scaling_matrix_inv)
        
        truc_sigma = torch.diag(truc_s)

        sqrtSigma = torch.sqrt(truc_sigma)
        svd_u = torch.matmul(truc_u, sqrtSigma).cpu().to(dtype)
        svd_v = torch.matmul(sqrtSigma, truc_v).cpu().to(dtype)
        
        svd_layer = SVDLinearLayer(
            vt_parameter=svd_v,
            u_parameter=svd_u,
            bias=b,
        )
        
        replace_module_by_name(model, name, svd_layer)
        W = W_scale = scaling_matrix_inv = scaling_diag_matrix = U = S = VT  = truc_s = truc_u = truc_v = sqrtSigma = None
        del  W, W_scale, scaling_matrix_inv, scaling_diag_matrix, U, S, VT, truc_s, truc_u, truc_v, sqrtSigma
        
    torch.cuda.empty_cache()  # --- CHANGE: Clear cache after processing each layer
    gc.collect()  # --- CHANGE: Collect garbage to free memory
    
print("SVD decomposition completed.")

model.to("cpu")  # Move model back to GPU for further processing
torch.cuda.empty_cache()  # Clear cache after SVD decomposition

filename = f"SVD_LLM_{model_name.split('/')[-1]}_r{RATIO}_cs{CALIB_SAMPLES}_s{SEED}"
save_path = get_unique_path(f"{OUTPUT_DIR_BASE}/{filename}.pt")

torch.save(model.state_dict(), save_path)
print(f"Model saved to {save_path}")

final_params = sum(p.numel() for p in model.parameters())
if args.extra_ratio is not None:
    for name in list(extra):
        v, u, b = extra.pop(name)
        replace_module_by_name(model, name, SVDLinearLayer(vt_parameter=v, u_parameter=u, bias=b))
    extra_path = get_unique_path(f"{OUTPUT_DIR_BASE}/SVD_LLM_{model_name.split('/')[-1]}_r{args.extra_ratio}_cs{CALIB_SAMPLES}_s{SEED}.pt")
    torch.save(model.state_dict(), extra_path)
    print(f"Model saved to {extra_path}; parameters: {sum(p.numel() for p in model.parameters())}")
print("Number of parameters after GSVD compression:", final_params)
model_size_gb = final_params * 4 / (1024 ** 3)
print(f"Model size after GSVD compression: {model_size_gb:.2f} GB")
print(f"Compression ratio: {final_params / og_num_params:.2f}")

end_time = time.time()
duration = end_time - start_time
peak_vram = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 3) if torch.cuda.is_available() else 0.0
# ru_maxrss is in kilobytes on Linux
peak_cpu_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)

print("\n--- Performance Metrics ---")
print(f"Execution Time: {duration:.2f} seconds")
print(f"Peak VRAM: {peak_vram:.2f} GB")
print(f"Peak CPU RAM: {peak_cpu_ram:.2f} GB")
