import torch
import torch.nn as nn
import math
import argparse
import json
import os
import copy
import numpy as np
import resource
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
    parser.add_argument('--lb', type=float, default=0.0, help="Lower bound multiplier for ranks (default: 0.0 from grid search)")
    parser.add_argument('--ub', type=float, default=1.0, help="Upper bound multiplier for ranks (default: 1.0 from grid search)")
    parser.add_argument('--bounds', type=float, nargs=2, help="Set both lower and upper bound multipliers (e.g., --bounds 0.05 1.0)")
    parser.add_argument('--rank-step', type=int, default=1, help="Step size for rank hardware alignment (default: 1 = no alignment, as in the paper's accuracy experiments; 32 = Tensor-Core alignment)")
    parser.add_argument('--init', type=str, default="proportional", choices=['proportional', 'mean', 'lower', 'upper', 'random', 'uniform'], help="Initialization strategy for the solver (default: proportional, as in the paper)")
    parser.add_argument('--target-hetero', type=float, default=None, help="Target maximum heterogeneity (std dev of rank ratios). E.g., 0.1")
    parser.add_argument('--ftol', type=float, default=1e-6, help="SLSQP ftol (1e-6 = SciPy default, as used for the paper)")
    parser.add_argument('--maxiter', type=int, default=10000, help="SLSQP maximum iterations")
    parser.add_argument('--seed', type=int, default=42, help="Seed for calibration sample selection and solver initialisation noise")
    args = parser.parse_args()
    np.random.seed(args.seed)

    if args.bounds:
        args.lb, args.ub = sorted(args.bounds)
    
    if args.lb > args.ub:
        print(f"Warning: lb ({args.lb}) is greater than ub ({args.ub}). Swapping them.")
        args.lb, args.ub = args.ub, args.lb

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
            batch_size=args.batch_size, nsamples=args.calib_samples, seed=args.seed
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

                    # ── 1. Accumulate H on GPU chunk-by-chunk — never allocate full X ───
                    H = torch.zeros(in_f, in_f, dtype=torch.float32, device=DEVICE)
                    n_total = 0
                    for x_chunk in noisy_inputs[sub_name]:
                        x = x_chunk.view(-1, in_f).float().to(DEVICE)
                        H.addmm_(x.T, x)
                        n_total += x.shape[0]
                        del x
                    H /= n_total
                    del noisy_inputs[sub_name]  # free activations immediately

                    # ── 2. Eigendecomposition on GPU ─────────────────────────────────────
                    L, V = torch.linalg.eigh(H)
                    del H
                    L = torch.clamp(L, min=1e-8).sqrt_()  # in-place sqrt

                    # ── 3. W_whitened step-by-step to avoid extra [out_f, in_f] copies ──
                    WV = W @ V
                    del W
                    WV *= L.unsqueeze(0)   # in-place scale
                    del L
                    W_whitened = WV @ V.T
                    del WV, V

                    # ── 4. svdvals skips U and VT entirely ───────────────────────────────
                    S = torch.linalg.svdvals(W_whitened)
                    del W_whitened

                    singular_values_dict[full_name] = S.cpu()
                    del S
                    torch.cuda.empty_cache()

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
    
    # Jacobian of the objective: array of exact derivatives
    def objective_jac(k):
        # CubicSpline(x, y)(k, nu=1) returns the first derivative
        return np.array([-splines[i](k[i], nu=1) for i in range(len(k))])
        
    # Constraint: sum(k_l * param_costs) <= target_params
    def constraint_func(k):
        # NOTE (revision-r1): un-normalised form, as used to produce the paper's rank allocations (commit acc1df2).
        # The normalised variant introduced later made SLSQP stop early without activating the h_target constraint.
        return target_params - np.sum(k * param_costs)

    # Jacobian of the constraint: -param_costs
    def constraint_jac(k):
        return -np.array(param_costs)
        
    constraints = [{'type': 'ineq', 'fun': constraint_func, 'jac': constraint_jac}]

    if args.target_hetero is not None:
        def hetero_constraint_func(k):
            ratios = k / np.array(max_ranks)
            return args.target_hetero - np.std(ratios)
            
        def hetero_constraint_jac(k):
            m = np.array(max_ranks)
            x = k / m
            N = len(x)
            mean_x = np.mean(x)
            std_x = np.std(x)
            if std_x < 1e-8:
                return np.zeros_like(k)
            jac_x = (x - mean_x) / (N * std_x)
            return -jac_x / m
            
        constraints.append({'type': 'ineq', 'fun': hetero_constraint_func, 'jac': hetero_constraint_jac})
    
    # Bounds: defined by lb and ub multipliers
    bounds = [(max(1.0, args.lb * mr), max(1.0, args.ub * mr)) for mr in max_ranks]
    
    # Pre-check feasibility of bounds
    min_cost = np.sum([b[0] * c for b, c in zip(bounds, param_costs)])
    max_cost = np.sum([b[1] * c for b, c in zip(bounds, param_costs)])
    
    if target_params < min_cost:
        print(f"Warning: Target params ({target_params}) is less than minimum possible cost ({min_cost:.0f}). Relaxing lower bounds.")
        bounds = [(1.0, b[1]) for b in bounds]
    elif target_params > max_cost:
        print(f"Warning: Target params ({target_params}) is greater than maximum possible cost ({max_cost:.0f}). Relaxing upper bounds.")
        bounds = [(b[0], mr) for b, mr in zip(bounds, max_ranks)]

    # Initial guess based on selected strategy
    if args.init == 'proportional':
        initial_sum = np.sum([np.mean(b) * c for b, c in zip(bounds, param_costs)])
        scale = min(1.0, target_params / initial_sum) if initial_sum > 0 else 1.0
        k0 = np.array([np.clip(np.mean(b) * scale, b[0], b[1]) for b in bounds])
    elif args.init == 'mean':
        k0 = np.array([np.mean(b) for b in bounds])
    elif args.init == 'lower':
        k0 = np.array([b[0] for b in bounds])
    elif args.init == 'upper':
        k0 = np.array([b[1] for b in bounds])
    elif args.init == 'random':
        k0 = np.array([np.random.uniform(b[0], b[1]) for b in bounds])
    elif args.init == 'uniform':
        # Start at exactly the target ratio for all layers
        k0 = np.array([args.ratio * mr for mr in max_ranks])
        k0 = np.clip(k0, [b[0] for b in bounds], [b[1] for b in bounds])
    else:
        # Default to proportional
        initial_sum = np.sum([np.mean(b) * c for b, c in zip(bounds, param_costs)])
        scale = min(1.0, target_params / initial_sum) if initial_sum > 0 else 1.0
        k0 = np.array([np.clip(np.mean(b) * scale, b[0], b[1]) for b in bounds])

    # Optimize!
    result = minimize(
        objective, 
        k0, 
        method='SLSQP', 
        jac=objective_jac,
        bounds=bounds, 
        constraints=constraints,
        options={'disp': True, 'maxiter': args.maxiter, 'ftol': args.ftol}
    )
    
    print(f"Optimization Success: {result.success}")
    print(f"Message: {result.message}")
    
    optimized_k = result.x
    
    # Step 5: Target Rank Extraction (Greedy Rounding)
    print("\nStep 5: Target Rank Extraction (Greedy Rounding)")
    dynamic_ranks = {}
    extracted_params = 0
    
    for i, name in enumerate(names):
        # Round initially to nearest rank_step, but keep it within bounds and at least 1
        r_step = args.rank_step
        final_rank = int(round(optimized_k[i] / r_step)) * r_step
        
        if final_rank < r_step:
            final_rank = max(1, int(round(optimized_k[i])))
            
        final_rank = max(1, min(final_rank, max_ranks[i]))
        dynamic_ranks[name] = final_rank
        extracted_params += final_rank * param_costs[i]

    # Greedy adjustment to tightly match target_params
    diff = extracted_params - target_params
    
    # Precompute current gains and losses
    current_losses = np.full(len(names), np.inf)
    current_gains = np.full(len(names), -np.inf)
    
    for i in range(len(names)):
        r = dynamic_ranks[names[i]]
        if r > bounds[i][0]:
            current_losses[i] = (splines[i](r) - splines[i](r - 1)) / param_costs[i]
        if r < max_ranks[i]:
            current_gains[i] = (splines[i](r + 1) - splines[i](r)) / param_costs[i]

    if diff > 0:
        pbar = tqdm(total=diff, desc="Greedy Rounding (Decreasing)")
        while extracted_params > target_params:
            best_idx = np.argmin(current_losses)
            if current_losses[best_idx] == np.inf:
                break
            
            dynamic_ranks[names[best_idx]] -= 1
            extracted_params -= param_costs[best_idx]
            pbar.update(param_costs[best_idx])
            
            r = dynamic_ranks[names[best_idx]]
            if r > bounds[best_idx][0]:
                current_losses[best_idx] = (splines[best_idx](r) - splines[best_idx](r - 1)) / param_costs[best_idx]
            else:
                current_losses[best_idx] = np.inf
                
            if r < max_ranks[best_idx]:
                current_gains[best_idx] = (splines[best_idx](r + 1) - splines[best_idx](r)) / param_costs[best_idx]
            else:
                current_gains[best_idx] = -np.inf
        pbar.close()
    elif diff < 0:
        pbar = tqdm(total=-diff, desc="Greedy Rounding (Increasing)")
        while True:
            valid_mask = (extracted_params + np.array(param_costs)) <= target_params
            valid_gains = np.where(valid_mask, current_gains, -np.inf)
            
            best_idx = np.argmax(valid_gains)
            if valid_gains[best_idx] == -np.inf:
                break
                
            dynamic_ranks[names[best_idx]] += 1
            extracted_params += param_costs[best_idx]
            pbar.update(param_costs[best_idx])
            
            r = dynamic_ranks[names[best_idx]]
            if r > bounds[best_idx][0]:
                current_losses[best_idx] = (splines[best_idx](r) - splines[best_idx](r - 1)) / param_costs[best_idx]
            else:
                current_losses[best_idx] = np.inf
                
            if r < max_ranks[best_idx]:
                current_gains[best_idx] = (splines[best_idx](r + 1) - splines[best_idx](r)) / param_costs[best_idx]
            else:
                current_gains[best_idx] = -np.inf
        pbar.close()

    print(f"Target Budget Params: {target_params}")
    print(f"Extracted Discrete Params: {extracted_params}")
    
    # Calculate and print heterogeneity
    final_ratios = []
    for i, name in enumerate(names):
        r = dynamic_ranks[name]
        final_ratios.append(r / max_ranks[i])
    
    hetero = np.std(final_ratios)
    print(f"Rank Heterogeneity (Std Dev of ratios): {hetero:.6f}")

    peak_vram_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    peak_vram_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    peak_cpu = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)

    print(f"Peak VRAM Allocated: {peak_vram_allocated:.3f} GB")
    print(f"Peak VRAM Reserved: {peak_vram_reserved:.3f} GB")
    print(f"Peak CPU RAM: {peak_cpu:.3f} GB")

    output_data = {
        "_metadata": {
            "lb": args.lb,
            "ub": args.ub,
            "init": args.init,
            "target_ratio": args.ratio,
            "energy": float(-result.fun) if result.success else None,
            "heterogeneity": float(hetero),
            "peak_vram_allocated_gb": float(peak_vram_allocated),
            "peak_vram_reserved_gb": float(peak_vram_reserved),
            "peak_cpu_ram_gb": float(peak_cpu)
        }
    }
    output_data.update(dynamic_ranks)

    with open(args.output_file, 'w') as f:
        json.dump(output_data, f, indent=4)

if __name__ == "__main__":
    main()
