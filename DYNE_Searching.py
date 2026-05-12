import torch
import torch.nn as nn
import math
import argparse
import json
import os
import copy
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from utils.utils import get_calib_train_data, get_transformer_layers, move_kwargs_to_device, move_args_to_device
from modules.modules import Catcher

def get_rope_kwargs(layer, kwargs, device, seqlen):
    if 'position_embeddings' in kwargs and kwargs['position_embeddings'] is not None:
        return kwargs
    if not (hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'rotary_emb')):
        return kwargs
    position_ids = kwargs.get('position_ids')
    if position_ids is None:
        position_ids = torch.arange(seqlen, device=device).unsqueeze(0)
    else:
        position_ids = position_ids.to(device)
    with torch.no_grad():
        head_dim = layer.self_attn.head_dim
        dummy = torch.zeros(1, seqlen, head_dim, device=device)
        cos, sin = layer.self_attn.rotary_emb(dummy, position_ids)
        kwargs['position_embeddings'] = (cos, sin)
    return kwargs

def main():
    parser = argparse.ArgumentParser(description="DyNE-SVD Phase I: Global Rank Allocation via SciPy")
    parser.add_argument('--model-name', type=str, default="huggyllama/llama-7b")
    parser.add_argument('--seqlen', type=int, default=2048)
    parser.add_argument('--ratio', type=float, default=0.6)
    parser.add_argument('--calib-samples', type=int, default=128)
    parser.add_argument('--calib-dataset', type=str, default="wikitext2")
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--output-file', type=str, default="dynamic_ranks_scipy.json")
    parser.add_argument('--whitening-cache', type=str, default=None, help="Path to save/load the whitened singular values cache (e.g. llama7b-whitened.pt)")
    parser.add_argument('--dobi', action='store_true', help="Use Dobi-SVD constraints and map ranks to dynamic ratios")
    args = parser.parse_args()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    layer_metadata = {}
    singular_values_dict = {}
    total_original_params = 0

    loaded_cache = False
    if args.whitening_cache and os.path.exists(args.whitening_cache):
        print(f"Loading whitened SVD cache from {args.whitening_cache}...")
        cache = torch.load(args.whitening_cache, map_location='cpu')
        layer_metadata = cache['layer_metadata']
        singular_values_dict = cache['singular_values_dict']
        total_original_params = cache['total_original_params']
        loaded_cache = True
    
    if not loaded_cache:
        print(f"Loading model: {args.model_name}")
        model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.bfloat16)
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        
        for p in model.parameters():
            p.requires_grad_(False)

        print("Loading calibration data...")
        calib_data = get_calib_train_data(
            name=args.calib_dataset, tokenizer=tokenizer, seqlen=args.seqlen, 
            batch_size=args.batch_size, nsamples=args.calib_samples, seed=42
        )

        clean_hidden_states = []
        layer_kwargs = []
        layer_args = []

        model.eval().to('cpu')
        transformer_layers, layer_prefix = get_transformer_layers(model)

        original_layer_0 = transformer_layers[0]
        transformer_layers[0] = Catcher(original_layer_0, clean_hidden_states, layer_kwargs, layer_args)

        print("Step 0: Calibration Data Catching...")
        with torch.no_grad():
            for batch in tqdm(calib_data, desc="Catching architecture inputs"):
                input_ids = batch['input_ids'].to('cpu')
                attention_mask = batch['attention_mask'].to('cpu')
                try:
                    model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                except ValueError:
                    pass 

        transformer_layers[0] = original_layer_0
        torch.cuda.empty_cache()

        TARGET_PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        
        # Step 1: Matrix Initialization and SVD on Whitened Weights
        print("\nStep 1: Matrix Initialization and SVD on Whitened Weights")
        for layer_idx, layer in enumerate(tqdm(transformer_layers, desc="Computing Whitened SVDs")):
            layer_name = f"{layer_prefix}.{layer_idx}"
            layer.to(DEVICE)
            
            # Hook inputs
            noisy_inputs = {}
            def get_hook(name):
                def hook(mod, inp, out):
                    if name not in noisy_inputs: noisy_inputs[name] = []
                    noisy_inputs[name].append(inp[0].detach().cpu())
                return hook

            handles = []
            for sub_name, module in layer.named_modules():
                if isinstance(module, nn.Linear) and sub_name.split('.')[-1] in TARGET_PROJS:
                    handles.append(module.register_forward_hook(get_hook(sub_name)))

            next_clean_states = []
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    inp = clean_hidden_states[i].to(DEVICE)
                    kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    kwargs = get_rope_kwargs(layer, kwargs, DEVICE, args.seqlen)
                    args_dev = move_args_to_device(layer_args[i], DEVICE)
                    out = layer(inp, *args_dev, **kwargs)[0]
                    next_clean_states.append(out.cpu())

            for h in handles: h.remove()
            
            for sub_name, module in layer.named_modules():
                if isinstance(module, nn.Linear) and sub_name.split('.')[-1] in TARGET_PROJS:
                    full_name = f"{layer_name}.{sub_name}"
                    W = module.weight.data.float().to(DEVICE)
                    out_f, in_f = W.shape
                    
                    layer_metadata[full_name] = {'out_f': out_f, 'in_f': in_f}
                    total_original_params += (out_f * in_f)
                    
                    X = torch.cat(noisy_inputs[sub_name], dim=0).view(-1, in_f).float().to(DEVICE)
                    
                    # Second-order activation statistics for whitening
                    H = torch.matmul(X.T, X) / X.shape[0]
                    
                    # Whitened weights
                    L, V = torch.linalg.eigh(H)
                    L = torch.clamp(L, min=1e-8)
                    H_half = V @ torch.diag(torch.sqrt(L)) @ V.T
                    
                    W_whitened = torch.matmul(W, H_half)
                    
                    # Initial SVD on whitened weights
                    U, S, VT = torch.linalg.svd(W_whitened, full_matrices=False)
                    
                    singular_values_dict[full_name] = S.cpu()
                    
                    del W, X, H, L, V, H_half, W_whitened, U, S, VT

            clean_hidden_states = next_clean_states
            layer.to('cpu')
            torch.cuda.empty_cache()
        
        if args.whitening_cache:
            print(f"Saving whitened SVD cache to {args.whitening_cache}...")
            torch.save({
                'layer_metadata': layer_metadata,
                'singular_values_dict': singular_values_dict,
                'total_original_params': total_original_params
            }, args.whitening_cache)

    target_params = int(total_original_params * args.ratio)
    print(f"Total Params: {total_original_params}, Target Params: {target_params}")

    # Step 2: Fit the Spline (The Continuous Proxy)
    print("\nStep 2: Fit the Spline (Continuous Proxy)")
    splines = []
    max_ranks = []
    param_costs = []
    names = []

    for name, metadata in layer_metadata.items():
        out_f, in_f = metadata['out_f'], metadata['in_f']
        # maximum rank strictly below the break-even point for parameter efficiency
        if args.dobi:
            max_rank = min(out_f, in_f)
        else:
            max_rank = max(1, (out_f * in_f - 1) // (out_f + in_f))
        
        S = singular_values_dict[name].numpy()
        
        actual_max_rank = min(max_rank, len(S))
        S = S[:actual_max_rank]
        
        ranks = np.arange(1, actual_max_rank + 1)
        energies = np.cumsum(S**2) / np.sum(S**2)
        
        # Fit cubic spline to discrete energy curve
        spline = CubicSpline(ranks, energies)
        
        splines.append(spline)
        max_ranks.append(actual_max_rank)
        param_costs.append(max(out_f, in_f) if args.dobi else out_f + in_f)
        names.append(name)

    # Step 3 & 4: SciPy Solver
    print("\nStep 3 & 4: Running SciPy Solver...")
    
    # Objective: Maximize total energy -> minimize negative total energy
    def objective(k):
        return -np.sum([splines[i](k[i]) for i in range(len(k))])
        
    # Constraint: sum(k_l * param_costs) <= target_params
    def constraint_func(k):
        return target_params - np.sum(k * param_costs)
        
    constraints = [{'type': 'ineq', 'fun': constraint_func}]
    
    # Bounds: 20% to 80% of actual_max_rank
    bounds = [(max(1.0, 0.2 * mr), max(1.0, 0.8 * mr)) for mr in max_ranks]
    # No bounds, let the solver find the optimal ranks
    # bounds = [(0.1, mr) for mr in max_ranks]
    
    # Pre-check feasibility of bounds
    min_cost = np.sum([b[0] * c for b, c in zip(bounds, param_costs)])
    max_cost = np.sum([b[1] * c for b, c in zip(bounds, param_costs)])
    
    if target_params < min_cost:
        print(f"Warning: Target params ({target_params}) is less than minimum possible cost ({min_cost:.0f}). Relaxing lower bounds.")
        bounds = [(1.0, b[1]) for b in bounds]
    elif target_params > max_cost:
        print(f"Warning: Target params ({target_params}) is greater than maximum possible cost ({max_cost:.0f}). Relaxing upper bounds.")
        bounds = [(b[0], mr) for b, mr in zip(bounds, max_ranks)]

    # Initial guess: proportional allocation based on cost to meet target exactly
    initial_sum = np.sum([np.mean(b) * c for b, c in zip(bounds, param_costs)])
    scale = min(1.0, target_params / initial_sum) if initial_sum > 0 else 1.0
    k0 = np.array([np.clip(np.mean(b) * scale, b[0], b[1]) for b in bounds])

    # Optimize!
    result = minimize(
        objective, 
        k0, 
        method='SLSQP', 
        bounds=bounds, 
        constraints=constraints,
        options={'disp': True, 'maxiter': 1000}
    )
    
    print(f"Optimization Success: {result.success}")
    print(f"Message: {result.message}")
    
    optimized_k = result.x
    
    # Step 5: Target Rank Extraction
    print("\nStep 5: Target Rank Extraction (Greedy Rounding)")
    dynamic_ranks = {}
    extracted_params = 0
    
    for i, name in enumerate(names):
        final_rank = int(round(optimized_k[i]))
        final_rank = max(1, min(final_rank, max_ranks[i]))
        dynamic_ranks[name] = final_rank
        extracted_params += final_rank * param_costs[i]

    # Greedy adjustment to tightly match target_params
    diff = extracted_params - target_params
    if diff > 0:
        while extracted_params > target_params:
            min_energy_loss = float('inf')
            best_idx = -1
            for i in range(len(names)):
                r = dynamic_ranks[names[i]]
                if r > bounds[i][0]: # strictly respect lower bound loosely
                    loss = splines[i](r) - splines[i](r - 1)
                    loss_per_cost = loss / param_costs[i]
                    if loss_per_cost < min_energy_loss:
                        min_energy_loss = loss_per_cost
                        best_idx = i
            if best_idx == -1: break
            dynamic_ranks[names[best_idx]] -= 1
            extracted_params -= param_costs[best_idx]
    elif diff < 0:
        while True:
            max_energy_gain = -1
            best_idx = -1
            for i in range(len(names)):
                r = dynamic_ranks[names[i]]
                if r < max_ranks[i] and (extracted_params + param_costs[i] <= target_params):
                    gain = splines[i](r + 1) - splines[i](r)
                    gain_per_cost = gain / param_costs[i]
                    if gain_per_cost > max_energy_gain:
                        max_energy_gain = gain_per_cost
                        best_idx = i
            if best_idx == -1: break
            dynamic_ranks[names[best_idx]] += 1
            extracted_params += param_costs[best_idx]

    print(f"Target Budget Params: {target_params}")
    print(f"Extracted Discrete Params: {extracted_params}")
    
    if args.dobi:
        print("Remapping dynamic ranks to ratios for DOBI...")
        for name in names:
            r = dynamic_ranks[name]
            in_f = layer_metadata[name]['in_f']
            out_f = layer_metadata[name]['out_f']
            ratio = r / min(in_f, out_f)
            dynamic_ranks[name] = round(ratio, 6)
            
    print(f"Saving dynamic ranks to {args.output_file}")
    
    with open(args.output_file, 'w') as f:
        json.dump(dynamic_ranks, f, indent=4)

if __name__ == "__main__":
    main()
