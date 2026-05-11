import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy
import json
import argparse
import gc
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils.utils import (get_calib_train_data, get_transformer_layers, move_kwargs_to_device, move_args_to_device, resolve_dynamic_rank, replace_module_by_name)
from modules.modules import SVDLinearLayer, Catcher

# DyNE-SVD Phase II & III Distillation
# Objective: Layer-sequential distillation combining Elastic Boundary Propagation and CEACS

def add_rope_to_kwargs(layer, kwargs, device, seqlen):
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

def create_svd_layer(module, rank, device="cpu"):
    W = module.weight.data.float()
    U, S, VT = torch.linalg.svd(W, full_matrices=False)
    
    s_sqrt = torch.diag(torch.sqrt(S))
    vt_param = torch.matmul(s_sqrt[:rank, :rank], VT[:rank, :])
    u_param = torch.matmul(U[:, :rank], s_sqrt[:rank, :rank])
    
    bias = module.bias.data.clone() if getattr(module, 'bias', None) is not None else None
    
    # Cast parameters back to the original dtype (bfloat16) to avoid storage explosion
    target_dtype = module.weight.dtype
    svd_layer = SVDLinearLayer(
        vt_parameter=vt_param.to(target_dtype),
        u_parameter=u_param.to(target_dtype),
        bias=bias.to(target_dtype) if bias is not None else None
    ).to(device)
    
    return svd_layer

def get_attention_output(q_proj, k_proj, v_proj, hidden_states, kwargs, seqlen, num_heads, num_kv_heads, head_dim):
    q = q_proj(hidden_states)
    k = k_proj(hidden_states)
    v = v_proj(hidden_states)
    
    bsz = hidden_states.size(0)
    q_states = q.view(bsz, seqlen, num_heads, head_dim).transpose(1, 2)
    k_states = k.view(bsz, seqlen, num_kv_heads, head_dim).transpose(1, 2)
    v_states = v.view(bsz, seqlen, num_kv_heads, head_dim).transpose(1, 2)
    
    cos, sin = kwargs.get('position_embeddings', (None, None))
    if cos is not None and sin is not None:
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
        q_states, k_states = apply_rotary_pos_emb(q_states, k_states, cos, sin)
        
    if num_kv_heads != num_heads:
        k_states = k_states.repeat_interleave(num_heads // num_kv_heads, dim=1)
        v_states = v_states.repeat_interleave(num_heads // num_kv_heads, dim=1)
        
    attn_mask = kwargs.get('attention_mask')
    if attn_mask is not None:
        # F.scaled_dot_product_attention expects mask to have shape broadcastable to (bsz, heads, seqlen, seqlen)
        attn_output = F.scaled_dot_product_attention(q_states, k_states, v_states, attn_mask=attn_mask)
    else:
        attn_output = F.scaled_dot_product_attention(q_states, k_states, v_states, is_causal=True)
        
    attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
    return attn_output

def get_swiglu_output(gate_proj, up_proj, hidden_states):
    gate = gate_proj(hidden_states)
    up = up_proj(hidden_states)
    return F.silu(gate) * up

def scale_invariant_mse(y_pred, y_true, eps=1e-8):
    """
    Scale-invariant MSE: MSE(y, y_hat) / (E[y_hat^2] + eps)
    """
    y_pred = y_pred.float()
    y_true = y_true.float()
    mse = F.mse_loss(y_pred, y_true)
    target_sq_norm = torch.mean(y_true**2)
    return mse / (target_sq_norm + eps)

def main():
    parser = argparse.ArgumentParser(description="DyNE-SVD Phase II & III Distillation")
    parser.add_argument('--model-name', type=str, default="huggyllama/llama-7b")
    parser.add_argument('--dynamic-ranks', type=str, default="dynamic_ranks.json")
    parser.add_argument('--seqlen', type=int, default=2048)
    parser.add_argument('--calib-samples', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--output-path', type=str, default="compressed_model.pt")
    args = parser.parse_args()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Initialization and Target Rank Loading
    print(f"Loading Teacher model: {args.model_name}")
    teacher_model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.bfloat16)
    for p in teacher_model.parameters():
        p.requires_grad_(False)
    teacher_model.eval().to("cpu")

    print(f"Loading Student model: {args.model_name}")
    student_model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.bfloat16)
    student_model.eval().to("cpu")

    print(f"Loading dynamic ranks from {args.dynamic_ranks}")
    with open(args.dynamic_ranks, "r") as f:
        dynamic_ranks = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    calib_data = get_calib_train_data("wikitext2", tokenizer, args.calib_samples, args.seqlen, batch_size=args.batch_size)

    teacher_layers, layer_prefix = get_transformer_layers(teacher_model)
    student_layers, _ = get_transformer_layers(student_model)

    print("Catching initial inputs...")
    clean_hidden_states = []
    layer_kwargs = []
    layer_args = []

    original_layer_0 = teacher_layers[0]
    teacher_layers[0] = Catcher(original_layer_0, clean_hidden_states, layer_kwargs, layer_args)

    with torch.no_grad():
        for batch in tqdm(calib_data, desc="Catching architecture inputs"):
            input_ids = batch['input_ids'].to('cpu')
            attention_mask = batch['attention_mask'].to('cpu')
            try:
                teacher_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            except ValueError:
                pass

    teacher_layers[0] = original_layer_0

    # Initialize Student with SVD
    print("Decomposing student model with SVD...")
    TARGET_PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    for layer_idx, layer in enumerate(tqdm(student_layers, desc="Initializing SVD in Student")):
        layer_name = f"{layer_prefix}.{layer_idx}"
        for sub_name, module in layer.named_modules():
            if isinstance(module, nn.Linear) and sub_name.split('.')[-1] in TARGET_PROJS:
                full_name = f"{layer_name}.{sub_name}"
                out_f, in_f = module.out_features, module.in_features
                rank = resolve_dynamic_rank(full_name, in_f, out_f, dynamic_ranks, 0.6, args.seqlen)
                svd_layer = create_svd_layer(module, rank, "cpu")
                replace_module_by_name(layer, sub_name, svd_layer)
                
    # 2. Hardware-Aware VRAM Scoping (Outer Loop)
    student_inputs = [x.clone() for x in clean_hidden_states]
    teacher_inputs = [x.clone() for x in clean_hidden_states]

    num_heads = teacher_model.config.num_attention_heads
    num_kv_heads = getattr(teacher_model.config, 'num_key_value_heads', num_heads)
    hidden_size = teacher_model.config.hidden_size
    head_dim = hidden_size // num_heads

    for layer_idx in range(len(teacher_layers)):
        print(f"\nProcessing Layer {layer_idx}")
        t_layer = teacher_layers[layer_idx].to(DEVICE).eval()
        s_layer = student_layers[layer_idx].to(DEVICE).train()

        t_q = t_layer.self_attn.q_proj
        t_k = t_layer.self_attn.k_proj
        t_v = t_layer.self_attn.v_proj
        t_o = t_layer.self_attn.o_proj
        t_gate = t_layer.mlp.gate_proj
        t_up = t_layer.mlp.up_proj
        t_down = t_layer.mlp.down_proj

        s_q = s_layer.self_attn.q_proj
        s_k = s_layer.self_attn.k_proj
        s_v = s_layer.self_attn.v_proj
        s_o = s_layer.self_attn.o_proj
        s_gate = s_layer.mlp.gate_proj
        s_up = s_layer.mlp.up_proj
        s_down = s_layer.mlp.down_proj

        optimizer = torch.optim.AdamW(s_layer.parameters(), lr=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

        # 3. Elastic Boundary Propagation (Phase II) & 5. CEACS Dual-Objective Loss (Phase III)
        for epoch in range(args.epochs):
            gamma_l = 1.0 - (epoch / (args.epochs - 1)) if args.epochs > 1 else 0.0
            epoch_loss = 0
            
            for i in range(len(teacher_inputs)):
                X_teacher = teacher_inputs[i].to(DEVICE)
                X_student_noisy = student_inputs[i].to(DEVICE)
                
                kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                kwargs = add_rope_to_kwargs(t_layer, kwargs, DEVICE, args.seqlen)
                
                X_blended = (1 - gamma_l) * X_student_noisy + gamma_l * X_teacher
                
                optimizer.zero_grad()
                
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    with torch.no_grad():
                        t_norm1 = t_layer.input_layernorm(X_teacher)
                        t_attn_out = get_attention_output(t_q, t_k, t_v, t_norm1, kwargs, args.seqlen, num_heads, num_kv_heads, head_dim)
                        t_o_out = t_o(t_attn_out)
                        t_resid1 = X_teacher + t_o_out
                        t_norm2 = t_layer.post_attention_layernorm(t_resid1)
                        t_swiglu_out = get_swiglu_output(t_gate, t_up, t_norm2)
                        t_down_out = t_down(t_swiglu_out)
                    
                    # Forward with Blended Input (Local Filtration)
                    s_norm1_b = s_layer.input_layernorm(X_blended)
                    s_attn_out_b = get_attention_output(s_q, s_k, s_v, s_norm1_b, kwargs, args.seqlen, num_heads, num_kv_heads, head_dim)
                    s_o_out_b = s_o(s_attn_out_b)
                    s_resid1_b = X_blended + s_o_out_b
                    s_norm2_b = s_layer.post_attention_layernorm(s_resid1_b)
                    s_swiglu_out_b = get_swiglu_output(s_gate, s_up, s_norm2_b)
                    s_down_out_b = s_down(s_swiglu_out_b)
                    
                    # Forward with Clean Input (Global Alignment)
                    s_norm1_c = s_layer.input_layernorm(X_teacher)
                    s_attn_out_c = get_attention_output(s_q, s_k, s_v, s_norm1_c, kwargs, args.seqlen, num_heads, num_kv_heads, head_dim)
                    s_o_out_c = s_o(s_attn_out_c)
                    s_resid1_c = X_teacher + s_o_out_c
                    s_norm2_c = s_layer.post_attention_layernorm(s_resid1_c)
                    s_swiglu_out_c = get_swiglu_output(s_gate, s_up, s_norm2_c)
                    s_down_out_c = s_down(s_swiglu_out_c)
                    
                    # CEACS Dual-Objective Loss with Scale-Invariant MSE
                    lambda_l = 0.5 # Weighting parameter
                    
                    loss_attn = scale_invariant_mse(s_attn_out_b, t_attn_out) + lambda_l * scale_invariant_mse(s_attn_out_c, t_attn_out)
                    loss_o = scale_invariant_mse(s_o_out_b, t_o_out) + lambda_l * scale_invariant_mse(s_o_out_c, t_o_out)
                    loss_swiglu = scale_invariant_mse(s_swiglu_out_b, t_swiglu_out) + lambda_l * scale_invariant_mse(s_swiglu_out_c, t_swiglu_out)
                    loss_down = scale_invariant_mse(s_down_out_b, t_down_out) + lambda_l * scale_invariant_mse(s_down_out_c, t_down_out)
                    
                    loss = loss_attn + loss_o + loss_swiglu + loss_down
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(s_layer.parameters(), 5.0)
                optimizer.step()
                
                epoch_loss += loss.item()
            print(f"Epoch {epoch+1}/{args.epochs} - Loss: {epoch_loss/len(teacher_inputs):.4f} - Gamma: {gamma_l:.2f} - LR: {optimizer.param_groups[0]['lr']:.2e}")
            scheduler.step()

        # 6. Cleanup and Advancement
        s_layer.eval()
        
        # Lock factor matrices and generate noisy output for next layer
        next_student_inputs = []
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for i in range(len(student_inputs)):
                X_student = student_inputs[i].to(DEVICE)
                kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                args_dev = move_args_to_device(layer_args[i], DEVICE)
                out = s_layer(X_student, *args_dev, **kwargs)[0]
                next_student_inputs.append(out.cpu())
                
        next_teacher_inputs = []
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for i in range(len(teacher_inputs)):
                X_teacher = teacher_inputs[i].to(DEVICE)
                kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                args_dev = move_args_to_device(layer_args[i], DEVICE)
                out = t_layer(X_teacher, *args_dev, **kwargs)[0]
                next_teacher_inputs.append(out.cpu())
                
        student_inputs = next_student_inputs
        teacher_inputs = next_teacher_inputs
        
        t_layer.to("cpu")
        s_layer.to("cpu")
        torch.cuda.empty_cache()
        gc.collect()

    print(f"Saving compressed student model to {args.output_path}")
    torch.save(student_model.state_dict(), args.output_path)

if __name__ == "__main__":
    main()
