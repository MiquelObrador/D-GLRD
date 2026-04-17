import sys
import os

# Add parent directory to path so imports work when running as script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils.utils import (replace_module_by_name, get_calib_train_data,
                   get_truncate, load_eval_tokenized_dataset)
from modules.modules import SVDLinearLayer
from tqdm import tqdm
import argparse
import gc
import copy
import time
import resource

def main():
    start_time = time.time()
    parser = argparse.ArgumentParser(description="Compress an LLM using Swift-SVD.")
    parser.add_argument('--model-name', type=str, default="huggyllama/llama-7b", help='Hugging Face model identifier')
    parser.add_argument('--seqlen', type=int, default=2048, help='Sequence length for the model')
    parser.add_argument('--ratio', type=float, default=0.6, help='Compression ratio (uniform across layers)')
    parser.add_argument('--calib-samples', type=int, default=256    , help='Number of calibration samples')
    parser.add_argument('--calib-dataset', type=str, default="wikitext2", help='Calibration dataset to use')
    parser.add_argument('--batch-size', type=int, default=1, help='Batch size for calibration')
    parser.add_argument('--output-dir', type=str, default="results_swift", help='Base directory to save results')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {DEVICE}")

    # Set seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Loading model: {args.model_name}...")
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    for p in model.parameters():
        p.requires_grad_(False)
        
    og_num_params = sum(p.numel() for p in model.parameters())
    print(f"Original parameters: {og_num_params}")

    print("Loading calibration data...")
    dataset_cache_dir = "datasets"
    calib_data = get_calib_train_data(
        name=args.calib_dataset, tokenizer=tokenizer, seqlen=args.seqlen, 
        batch_size=args.batch_size, nsamples=args.calib_samples, seed=args.seed,
        dataset_cache_dir=dataset_cache_dir
    )
    
    # Extract linear layers excluding lm_head
    linear_layers = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name != "lm_head":
            linear_layers[name] = module

    print(f"Found {len(linear_layers)} linear layers to compress.")
    
    layer_covariances = {}
    for name, module in linear_layers.items():
        out_features = module.out_features
        # Initialize covariance matrix C on CPU to save VRAM
        layer_covariances[name] = torch.zeros((out_features, out_features), dtype=torch.float64, device='cpu')

    # Forward hooks
    hooks = []
    
    def get_forward_hook(name):
        def hook(module, input, output):
            # output shape: (batch, seqlen, out_features)
            Y = output.detach().to(torch.float64).view(-1, output.size(-1))
            # C += Y^T @ Y
            C = torch.matmul(Y.t(), Y).cpu()
            layer_covariances[name] += C
        return hook

    # Register hooks
    for name, module in linear_layers.items():
        hooks.append(module.register_forward_hook(get_forward_hook(name)))

    model.eval().to(DEVICE)
    
    print("Running calibration data through the model...")
    with torch.no_grad():
        for batch in tqdm(calib_data, desc="Calibration Forward Pass"):
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            model(input_ids=input_ids, attention_mask=attention_mask)
            
    # Remove hooks
    for hook in hooks:
        hook.remove()
        
    model.to('cpu')
    torch.cuda.empty_cache()

    print("Processing Eigendecomposition and layer replacement...")
    
    compressed_layers = set()
    
    for name, module in tqdm(linear_layers.items(), desc="Compressing Layers"):
        C = layer_covariances[name].to(torch.float32)
        C = torch.nan_to_num(C, nan=0.0, posinf=1e-5, neginf=-1e-5)
        weight = module.weight.data.float() # shape (out_features, in_features) -> (n, m)
        
        in_features, out_features = module.in_features, module.out_features
        
        # Determine k using the ratio
        k = get_truncate(in_features, out_features, args.ratio)

        # C = V diag(lambda) V.T -> ascending order from eigh
        eigenvalues, V = torch.linalg.eigh(C)
        
        # Get top-k right singular vectors corresponding to largest eigenvalues
        # eigh returns eigenvalues in ascending order, so take the last k
        V_k = V[:, -k:] # shape (n, k)
        
        # W_pt = weight (n, m)
        # A_k_T = V_k^T W_pt -> shape (k, n) @ (n, m) = (k, m)
        # B_k_T = V_k -> shape (n, k)
        
        vt_parameter = torch.matmul(V_k.t(), weight).to(torch.bfloat16) # shape (k, m)
        u_parameter = V_k.to(torch.bfloat16) # shape (n, k)
        
        bias = module.bias.data.bfloat16() if module.bias is not None else None
        
        svd_layer = SVDLinearLayer(
            vt_parameter=vt_parameter,
            u_parameter=u_parameter,
            bias=bias,
            from_savepoint=False
        )
        
        replace_module_by_name(model, name, svd_layer)
        compressed_layers.add(name)
        
        # Free memory
        layer_covariances[name] = None 
        del C, eigenvalues, V, V_k, weight, vt_parameter, u_parameter
        
    gc.collect()
    torch.cuda.empty_cache()
    
    filename = f"swiftsvd_{args.model_name.split('/')[-1]}_r{args.ratio}"
    save_path = f"{args.output_dir}/{filename}.pt"
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'compressed_layers': compressed_layers
    }, save_path)
    
    new_num_params = sum(p.numel() for p in model.parameters())

    end_time = time.time()
    duration = end_time - start_time
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0
    # ru_maxrss is in kilobytes on Linux
    peak_cpu_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
    
    print("\n--- Performance Metrics ---")
    print(f"Execution Time: {duration:.2f} seconds")
    print(f"Peak VRAM: {peak_vram:.2f} GB")
    print(f"Peak CPU RAM: {peak_cpu_ram:.2f} GB")
    
    # Calculate final PPL
    print("Evaluating Perplexity...")
    model.eval().bfloat16().to(DEVICE)
    loader = load_eval_tokenized_dataset(tokenizer, seq_len=model.config.max_position_embeddings, batch_size=4)
    nlls = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Calculating Final PPL"):
            batch = batch.to(DEVICE)
            outputs = model(batch, labels=batch)
            neg_log_likelihood = outputs.loss
            nlls.append(neg_log_likelihood)

    ppl = torch.exp(torch.stack(nlls).mean()).item()

    print(f"\nModel size after compression: {new_num_params * 2 / (1024 ** 3):.2f} GB")
    print(f"Compression ratio: {new_num_params / og_num_params:.2f}")
    print(f"Final Perplexity: {ppl}")
    
    

if __name__ == "__main__":
    main()
