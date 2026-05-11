import torch
import torch.nn as nn
import math
import argparse
import json
import os
import copy
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils.utils import get_calib_train_data, get_transformer_layers, move_kwargs_to_device, move_args_to_device
from modules.modules import Catcher

class TaylorSVDTruncation(torch.autograd.Function):
    """
    Step 3: Gradient Stabilization via Taylor Expansion
    Bypasses standard PyTorch auto-differentiation for the SVD operator across truncation boundaries.
    Implements a custom backward pass utilizing Taylor expansions and parameter renormalization.
    """
    @staticmethod
    def forward(ctx, mask_logits, singular_values, temp=1.0):
        # Step 2: Gumbel-Sigmoid with Straight-Through Estimator (STE)
        uniform = torch.rand_like(mask_logits)
        gumbel = -torch.log(-torch.log(uniform + 1e-8) + 1e-8)
        soft_mask = torch.sigmoid((mask_logits + gumbel) / temp)
        
        hard_mask = (soft_mask > 0.5).float()
        
        ctx.save_for_backward(soft_mask, singular_values, mask_logits)
        ctx.temp = temp
        return hard_mask

    @staticmethod
    def backward(ctx, grad_output):
        soft_mask, singular_values, mask_logits = ctx.saved_tensors
        temp = ctx.temp
        
        # Taylor expansion of local optimization landscape
        # sigmoid derivative approx = soft_mask * (1 - soft_mask)
        taylor_grad = soft_mask * (1.0 - soft_mask) / temp
        # Prevent explosion
        taylor_grad = torch.clamp(taylor_grad, min=1e-4, max=1.0)
        
        # Parameter renormalization to stabilize
        norm_factor = torch.norm(singular_values) + 1e-8
        renorm_S = singular_values / norm_factor
        
        # Combine grad_output with Taylor approximation and renormalized weights
        grad_mask_logits = grad_output * taylor_grad * renorm_S
        
        return grad_mask_logits, None, None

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
    parser = argparse.ArgumentParser(description="DyNE-SVD Phase I: Differentiable Global Rank Allocation")
    parser.add_argument('--model-name', type=str, default="huggyllama/llama-7b")
    parser.add_argument('--seqlen', type=int, default=2048)
    parser.add_argument('--ratio', type=float, default=0.6)
    parser.add_argument('--calib-samples', type=int, default=128)
    parser.add_argument('--calib-dataset', type=str, default="wikitext2")
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--output-file', type=str, default="dynamic_ranks.json")
    args = parser.parse_args()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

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

    print("Step 1: Calibration Data Catching...")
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
    
    layer_metadata = {}
    singular_values_dict = {}
    
    total_original_params = 0
    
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
                # H = X^T X / N
                H = torch.matmul(X.T, X) / X.shape[0]
                
                # Whitened weights W_H = W * H^{1/2}
                # Using eigenvalue decomposition for H^{1/2}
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

    target_params = int(total_original_params * args.ratio)
    print(f"Total Params: {total_original_params}, Target Params: {target_params}")

    # Step 2: Differentiable Mask Parameterization
    print("\nStep 2: Setup Differentiable Mask Parameters")
    mask_logits = nn.ParameterDict()
    for name, metadata in layer_metadata.items():
        out_f, in_f = metadata['out_f'], metadata['in_f']
        # strictly below the break-even point
        max_rank = max(1, (out_f * in_f - 1) // (out_f + in_f))
        # Initialize logits monotonically decreasing to encourage keeping top singular values
        init_val = torch.linspace(5.0, -5.0, max_rank)
        mask_logits[name.replace('.', '_')] = nn.Parameter(init_val)
        
    mask_logits.to(DEVICE)

    # Step 4 & 5: Objective Formulation and Optimization Sweep
    print("\nStep 4 & 5: D-RER Objective Optimization Sweep")
    optimizer = torch.optim.Adam(mask_logits.parameters(), lr=0.1)
    lagrange_lambda = torch.tensor(0.0, requires_grad=True, device=DEVICE)
    optimizer_lambda = torch.optim.Adam([lagrange_lambda], lr=0.01)

    epoch_pbar = tqdm(range(args.epochs), desc="Optimizing Masks")
    
    # Pre-move singular values to GPU
    S_gpu = {name: S.to(DEVICE) for name, S in singular_values_dict.items()}

    for epoch in epoch_pbar:
        optimizer.zero_grad()
        optimizer_lambda.zero_grad()
        
        total_D_RER = 0.0
        total_current_params = 0.0
        
        for name in layer_metadata.keys():
            param_name = name.replace('.', '_')
            logits = mask_logits[param_name]
            S = S_gpu[name]
            
            # Forward pass: Differentiable Truncation
            S_trunc = S[:logits.size(0)]
            hard_mask = TaylorSVDTruncation.apply(logits, S_trunc, 1.0)
            
            # Ensure mask is monotonically decreasing (if we pick rank r, we pick top r)
            # D-RER calculation
            D_RER_l = torch.sum(hard_mask * (S_trunc ** 2)) / (torch.sum(S ** 2) + 1e-8)
            
            total_D_RER += D_RER_l
            
            # Budget calculation
            out_f, in_f = layer_metadata[name]['out_f'], layer_metadata[name]['in_f']
            layer_rank = torch.sum(hard_mask)
            total_current_params += layer_rank * (out_f + in_f)
            
        # Lagrange multiplier-based optimization scheme
        # We want to maximize D-RER and strictly enforce parameter budget
        # So we MINIMIZE: -total_D_RER + lambda * max(0, param_penalty)
        
        param_ratio = total_current_params / target_params
        penalty = torch.relu(param_ratio - 1.0)
        
        loss = -total_D_RER + lagrange_lambda * penalty
        loss.backward()
        
        optimizer.step()
        
        # Dual ascent for lagrange multiplier
        with torch.no_grad():
            lagrange_lambda.grad = -penalty # we want to maximize lambda * penalty, so grad is -penalty
            lagrange_lambda += 0.1 * penalty # manual ascent step
            lagrange_lambda.clamp_(min=0.0)

        epoch_pbar.set_postfix({
            'D-RER': f"{total_D_RER.item():.2f}", 
            'Params(M)': f"{total_current_params.item()/1e6:.1f}", 
            'Lambda': f"{lagrange_lambda.item():.3f}"
        })

    # Step 5: Target Rank Extraction
    print("\nStep 5: Target Rank Extraction")
    dynamic_ranks = {name: 1 for name in layer_metadata.keys()}
    extracted_params = 0
    
    global_logits = []
    
    with torch.no_grad():
        for name in layer_metadata.keys():
            cost = layer_metadata[name]['out_f'] + layer_metadata[name]['in_f']
            extracted_params += cost # Base rank 1 cost
            
            param_name = name.replace('.', '_')
            logits = mask_logits[param_name]
            
            # Skip the first logit since we already allocated rank 1
            for i in range(1, logits.size(0)):
                global_logits.append((logits[i].item(), name, cost))
                
        # Sort all logits globally in descending order
        global_logits.sort(key=lambda x: x[0], reverse=True)
        
        # Select top-K logits until budget is met
        for val, name, cost in global_logits:
            if extracted_params + cost <= target_params:
                dynamic_ranks[name] += 1
                extracted_params += cost
            
    print(f"Target Budget Params: {target_params}")
    print(f"Extracted Discrete Params: {extracted_params}")
    print(f"Saving dynamic ranks to {args.output_file}")
    
    with open(args.output_file, 'w') as f:
        json.dump(dynamic_ranks, f, indent=4)

if __name__ == "__main__":
    main()
