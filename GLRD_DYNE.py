import sys
import os

# Add parent directory to path so imports work when running as script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch import nn
import torch.nn.functional as F
import math
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.activations import ACT2FN
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from utils.utils import (replace_module_by_name, get_calib_train_data,
                   get_truncate, get_transformer_layers, move_kwargs_to_device, move_args_to_device, resolve_dynamic_rank, predict_rank)
from modules.modules import SVDLinearLayer, FastHybridLoss, Catcher, SplitSVD_QKV, FusedSVD_GateUp
from tqdm import tqdm
import os
import argparse
import gc
import time
import copy
import ctypes
import resource

# --- Argument Parsing ---
parser = argparse.ArgumentParser(description="Compress a Hugging Face model using Efficient GLRD.")
parser.add_argument('--model-name', type=str, default="huggyllama/llama-7b", help='Hugging Face model identifier')
parser.add_argument('--seqlen', type=int, default=2048, help='Sequence length for the model')
parser.add_argument('--ratio', type=float, default=0.6, help='Compression ratio target for SVD')
parser.add_argument('--calib-samples', type=int, default=256, help='Number of calibration samples')
parser.add_argument('--calib-dataset', type=str, default="wikitext2", help='Calibration dataset to use')
parser.add_argument('--calib-batch-size', type=int, default=1, help='Batch size for calibration gradient descent (micro-batch)')
parser.add_argument('--calib-eff-batch-size', type=int, default=8, help='Effective batch size for calibration gradient accumulation')
parser.add_argument('--gradient-epochs', type=int, default=50, help='Number of epochs for calibration')
parser.add_argument('--batch-size', type=int, default=1, help='Batch size for global data gathering')
parser.add_argument('--mlp-chunk-seqlen', type=int, default=2048, help='Sequence chunk size for MLP/pointwise calibration. Tokens are independent in MLPs, so we can use a smaller seqlen to save VRAM. Set to 0 to disable chunking (use full seqlen).')
parser.add_argument('--output-dir-base', type=str, default="results", help='Base directory to save results')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
parser.add_argument('--act-func', type=str, choices=['aware', 'unaware'], default='aware', help='Whether to apply activation function before computing local loss (aware) or not (unaware)')
parser.add_argument('--qk-alpha', type=float, default=1.0, help='Alpha weight for q_proj and k_proj losses')
parser.add_argument('--default-alpha', type=float, default=1.0, help='Alpha weight for default linear layers')
parser.add_argument('--loss-mse-type', type=str, choices=['plain', 'weighted'], default='plain', help='Whether base MSE loss uses channel importance weighting (`weighted`) or not (`plain`)')
parser.add_argument('--loss-cos-type', type=str, choices=['plain', 'weighted'], default='weighted', help='Whether Cosine similarity loss is volume weighted (`weighted`) or not (`plain`)')
parser.add_argument('--no-joint-qkv', action='store_false', dest='joint_qkv', help='Disable joint optimization for Q, K, and V projections')
parser.set_defaults(joint_qkv=True)

rank_group = parser.add_mutually_exclusive_group()
rank_group.add_argument('--dynamic-ranks', type=str, default=None, help='Path to a JSON file containing dynamic exact low-ranks for each layer.')

args = parser.parse_args()

if args.dynamic_ranks:
    import json
    with open(args.dynamic_ranks, 'r') as f:
        dynamic_ranks = json.load(f)
    print(f"Loaded dynamic ranks from {args.dynamic_ranks}")
else:
    dynamic_ranks = None

DEVICE = "cuda"

# Set seed for reproducibility
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print("Flash SDP enabled:", torch.backends.cuda.flash_sdp_enabled())
print("Math SDP enabled:", torch.backends.cuda.math_sdp_enabled())
print("Mem‑efficient SDP enabled:", torch.backends.cuda.mem_efficient_sdp_enabled())
# Ensure directories exist
os.makedirs(args.output_dir_base, exist_ok=True)

start_time = time.perf_counter()

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

print(f"Loading model: {args.model_name}...")
model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(args.model_name)

# Ensure parameters don't require gradients to save VRAM natively
for p in model.parameters():
    p.requires_grad_(False)

og_num_params = sum(p.numel() for p in model.parameters())
print(f"Number of parameters before compression: {og_num_params}")

filename = f"glrd_{args.model_name.split('/')[-1]}_r{args.ratio}_g{args.gradient_epochs}_cb{args.calib_eff_batch_size}"
save_path = f"{args.output_dir_base}/{filename}.pt"

# Dynamically map activation function (Handles LLaMA's SwiGLU, ViT's GELU, OPT's ReLU seamlessly)
act_type = (
    getattr(model.config, "hidden_act", None)
    or getattr(model.config, "activation_function", None)
)
activation_fn = ACT2FN[act_type] if (act_type and act_type in ACT2FN) else nn.Identity()

# Use activation in calibration for MLP layers if --act-func is aware
use_post_act_calibration = (args.act_func == 'aware')

# Resolve MLP chunk seqlen: 0 means use full seqlen (no chunking)
mlp_chunk_seqlen = args.mlp_chunk_seqlen if args.mlp_chunk_seqlen > 0 else args.seqlen

def rechunk_seqlen(tensor, chunk_size):
    """Reshape (N, seqlen, D) → (N * seqlen/chunk, chunk, D).
    Since MLP tokens are independent, this is mathematically equivalent
    but uses chunk_size VRAM instead of seqlen VRAM per sample."""
    N, S, D = tensor.shape
    if chunk_size >= S:
        return tensor
    assert S % chunk_size == 0, f"seqlen {S} must be divisible by mlp_chunk_seqlen {chunk_size}"
    return tensor.reshape(N * (S // chunk_size), chunk_size, D)

print(
    f"Activation: '{act_type}'  |  "
    f"act-func: {args.act_func}  |  "
    f"post-act calibration={'enabled' if use_post_act_calibration else 'disabled'}  |  "
    f"joint-qkv: {args.joint_qkv}  |  "
    f"mlp-chunk-seqlen: {mlp_chunk_seqlen}"
)

print("Loading calibration data...")
calib_data = get_calib_train_data(
    name=args.calib_dataset, tokenizer=tokenizer, seqlen=args.seqlen, 
    batch_size=args.batch_size, nsamples=args.calib_samples, seed=args.seed
)

# --- THE ROLLING CLEAN STATE CALIBRATION ---
print("\n--- Starting Rolling Layer-wise Calibration ---")

print("Capturing initial embeddings and attention kwargs...")

clean_hidden_states = []
layer_kwargs = [] # Stores kwargs (like positional embeddings/masks) for each batch
layer_args = []   # Stores positional args (like attention_mask/position_ids) for each batch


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


# 1. Keep the model entirely on the CPU
model.eval().to('cpu')

transformer_layers, layer_prefix = get_transformer_layers(model)

# Mount the catcher to the first layer
original_layer_0 = transformer_layers[0]
transformer_layers[0] = Catcher(original_layer_0, clean_hidden_states, layer_kwargs, layer_args)

# 2. Push data through to catch the inputs ON THE CPU
with torch.no_grad():
    for batch in tqdm(calib_data, desc="Catching architecture inputs (CPU)"):
        input_ids = batch['input_ids'].to('cpu')
        attention_mask = batch['attention_mask'].to('cpu')
        try:
            # We must use the base model to trigger kwargs generation
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        except ValueError:
            pass # Caught successfully!
        
        del input_ids, attention_mask

# Restore the model architecture
transformer_layers[0] = original_layer_0
model.to('cpu')
torch.cuda.empty_cache()

noisy_hidden_states = [h.clone() for h in clean_hidden_states]

# 2. Iterate layer by layer
for layer_idx, layer in enumerate(tqdm(transformer_layers, desc=f"Processing Transformer layers | Joint QKV: {args.joint_qkv}")):
    layer_name = f"{layer_prefix}.{layer_idx}"
    
    linear_names_in_layer = []
    for sub_name, module in layer.named_modules():
        if isinstance(module, nn.Linear):
            linear_names_in_layer.append(f"{layer_name}.{sub_name}")

    # Copy while still on CPU, then move both to GPU
    teacher_layer = copy.deepcopy(layer).to(DEVICE).eval()
    layer.to(DEVICE).eval()
    
    # Find all linear layers strictly relative to this layer (e.g., "self_attn.q_proj")
    linear_sub_names = [name for name, module in layer.named_modules() if isinstance(module, nn.Linear)]

    L_total = len(transformer_layers)
    depth_factor = (L_total - layer_idx) / L_total

    # ---------------------------------------------------------
    # ON-THE-FLY CALIBRATION LOOP (No Disk I/O)
    # ---------------------------------------------------------
    # Group layers for potential joint calibration (SwiGLU)
    linear_names_set = set(linear_sub_names)
    grouped_linears = []
    processed_linears = set()

    for name in linear_sub_names:
        if name in processed_linears: continue
        
        # In `aware` mode, we must calibrate gate_proj and up_proj jointly for SwiGLU.
        if args.act_func == "aware":
            if "gate_proj" in name:
                prefix = name.replace("gate_proj", "")
                up_name = prefix + "up_proj"
                if up_name in linear_names_set:
                    grouped_linears.append([name, up_name])
                    processed_linears.add(name)
                    processed_linears.add(up_name)
                    continue
            elif "up_proj" in name:
                prefix = name.replace("up_proj", "")
                gate_name = prefix + "gate_proj"
                if gate_name in linear_names_set:
                    if gate_name not in processed_linears:
                        grouped_linears.append([gate_name, name])
                        processed_linears.add(name)
                        processed_linears.add(gate_name)
                    continue
            elif "gate_up_proj" in name:
                # Fused gate+up projection (e.g. phi-4, Mistral-v0.3).
                # Tag with sentinel so the dispatch branch below can handle it.
                grouped_linears.append([name, "FUSED_GATE_UP"])
                processed_linears.add(name)
                continue

        if args.joint_qkv:
            if "q_proj" in name:
                prefix = name.replace("q_proj", "")
                k_name = prefix + "k_proj"
                v_name = prefix + "v_proj"
                if k_name in linear_names_set and v_name in linear_names_set:
                    grouped_linears.append([name, k_name, v_name])
                    processed_linears.add(name)
                    processed_linears.add(k_name)
                    processed_linears.add(v_name)
                    continue
            elif "k_proj" in name or "v_proj" in name:
                prefix = name.replace("k_proj", "").replace("v_proj", "")
                q_name = prefix + "q_proj"
                k_name = prefix + "k_proj"
                v_name = prefix + "v_proj"
                if q_name in linear_names_set and k_name in linear_names_set and v_name in linear_names_set:
                    if q_name not in processed_linears:
                        grouped_linears.append([q_name, k_name, v_name])
                        processed_linears.add(q_name)
                        processed_linears.add(k_name)
                        processed_linears.add(v_name)
                    continue
            elif "query_key_value" in name:
                grouped_linears.append([name, "SPLIT_QKV"])
                processed_linears.add(name)
                continue

        grouped_linears.append([name])
        processed_linears.add(name)

    for group in grouped_linears:
        if len(group) == 1:
            relative_name = group[0]
            full_name = f"{layer_name}.{relative_name}"
            module = layer.get_submodule(relative_name)

            # 1. On-The-Fly Activation & Target Gathering
            num_samples = len(clean_hidden_states)
            cpu_inputs = torch.empty((num_samples, args.seqlen, module.in_features), dtype=torch.bfloat16)
            cpu_inputs_n = torch.empty((num_samples, args.seqlen, module.in_features), dtype=torch.bfloat16)
            cpu_targets = torch.empty((num_samples, args.seqlen, module.out_features), dtype=torch.bfloat16)
            hook_state_in = {"idx": 0}
            hook_state_out = {"idx": 0}

            compute_importance = (args.loss_mse_type == 'weighted')
            running_importance = torch.zeros(module.out_features, dtype=torch.float32) if compute_importance else None
            
            def get_input_hook():
                def hook(mod, inp, out):
                    inp_tensor = inp[0].detach()
                    if inp_tensor.dim() == 2:
                        inp_tensor = inp_tensor.reshape(1, args.seqlen, -1)
                    cpu_inputs[hook_state_in["idx"]] = inp_tensor.cpu().bfloat16()[0]
                    hook_state_in["idx"] += 1
                return hook

            hook_state_in_n = {"idx": 0}
            def get_input_hook_n():
                def hook(mod, inp, out):
                    inp_tensor = inp[0].detach()
                    if inp_tensor.dim() == 2:
                        inp_tensor = inp_tensor.reshape(1, args.seqlen, -1)
                    cpu_inputs_n[hook_state_in_n["idx"]] = inp_tensor.cpu().bfloat16()[0]
                    hook_state_in_n["idx"] += 1
                return hook

            def get_output_hook():
                def hook(mod, inp, out):
                    out_tensor = out.detach()
                    if out_tensor.dim() == 2: 
                        out_tensor = out_tensor.reshape(1, args.seqlen, -1)
                    cpu_targets[hook_state_out["idx"]] = out_tensor.cpu().bfloat16()[0]
                    if compute_importance:
                        running_importance.add_(out_tensor.cpu().abs().mean(dim=(0, 1)).float())
                    hook_state_out["idx"] += 1
                return hook
                
            hook_handle = module.register_forward_hook(get_input_hook())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    batch_hidden = clean_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = layer(batch_hidden, *current_args, **current_kwargs) 
            hook_handle.remove()

            hook_handle = module.register_forward_hook(get_input_hook_n())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(noisy_hidden_states)):
                    batch_hidden = noisy_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = layer(batch_hidden, *current_args, **current_kwargs) 
            hook_handle.remove()

            teacher_module = teacher_layer.get_submodule(relative_name)
            hook_handle = teacher_module.register_forward_hook(get_output_hook())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    batch_hidden = clean_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = teacher_layer(batch_hidden, *current_args, **current_kwargs) 
            hook_handle.remove()
            
            if compute_importance:
                imp_weights = (running_importance / len(clean_hidden_states))
                imp_weights = torch.clamp(imp_weights / imp_weights.max(), min=0.01).to(DEVICE)
                del running_importance
            else:
                imp_weights = None
            
            module.to(DEVICE).float()
            W = module.weight.data.clone().to(DEVICE)
            b = module.bias.data.clone().to(DEVICE) if getattr(module, 'bias', None) is not None else None
            
            out_features, in_features = W.shape
            
            low_rank = resolve_dynamic_rank(full_name, in_features, out_features, dynamic_ranks, args.ratio, args.seqlen)
                
            print(f"Compressing {full_name} | Dims: ({out_features}, {in_features}) | Low rank: {low_rank}")
            
            U, S, VT = torch.linalg.svd(W, full_matrices=False)
            s_sqrt = torch.diag(torch.sqrt(S))
            svd_layer = SVDLinearLayer(
                vt_parameter=torch.matmul(s_sqrt[:low_rank, :low_rank], VT[:low_rank, :]),
                u_parameter=torch.matmul(U[:, :low_rank], s_sqrt[:low_rank, :low_rank]),
                bias=b,
            ).to(DEVICE).train()

            is_act_layer = "fc1" in relative_name or "dense_h_to_4h" in relative_name or "fc_in" in relative_name
            activation = activation_fn if (is_act_layer and use_post_act_calibration) else nn.Identity()

            optimizer = torch.optim.AdamW(svd_layer.parameters(), lr=5e-4, weight_decay=0.0, fused=True)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.gradient_epochs, eta_min=1e-6)
            
            if "q_proj" in relative_name or "k_proj" in relative_name: 
                current_alpha = args.qk_alpha
            else: 
                current_alpha = args.default_alpha

            current_mse_weights = imp_weights if args.loss_mse_type == 'weighted' else None    
            loss_fn = FastHybridLoss(alpha=current_alpha, weights=current_mse_weights).to(DEVICE)
            
            # cpu_inputs and cpu_targets are already tensors
            # Rechunk along sequence dim for MLP/pointwise layers (tokens are independent)
            cpu_inputs = rechunk_seqlen(cpu_inputs, mlp_chunk_seqlen)
            cpu_inputs_n = rechunk_seqlen(cpu_inputs_n, mlp_chunk_seqlen)
            cpu_targets = rechunk_seqlen(cpu_targets, mlp_chunk_seqlen)
            
            num_samples = cpu_inputs.size(0)
            pre_sliced_batches = [{'inp_c': cpu_inputs[i:i+args.calib_eff_batch_size], 'inp_n': cpu_inputs_n[i:i+args.calib_eff_batch_size], 'tgt': cpu_targets[i:i+args.calib_eff_batch_size]} 
                                  for i in range(0, num_samples, args.calib_eff_batch_size)]
            
            epoch_pbar = tqdm(range(args.gradient_epochs), desc=f"Optimizing {relative_name}", leave=False)
            for epoch in epoch_pbar:
                gamma_l = 1.0 - (epoch / max(1, args.gradient_epochs - 1))
                epoch_loss = 0
                for b_idx in torch.randperm(len(pre_sliced_batches)).tolist():
                    b_data = pre_sliced_batches[b_idx]
                    batch_act_c = b_data['inp_c'].to(DEVICE, non_blocking=True)
                    batch_act_n = b_data['inp_n'].to(DEVICE, non_blocking=True)
                    batch_tgt = b_data['tgt'].to(DEVICE, non_blocking=True)
                    
                    optimizer.zero_grad(set_to_none=True) 
                    loss_accum = 0
                    
                    global_target_scale = 0.0
                    global_mags_sum = 0.0
                    total_elements = 0
                    total_tokens = 0
                    with torch.no_grad():
                        for micro_start in range(0, batch_act.size(0), args.calib_batch_size):
                            tgt_m = batch_tgt[micro_start:micro_start+args.calib_batch_size]
                            target_f32 = activation(tgt_m).float()
                            global_target_scale += (target_f32 ** 2).sum().item()
                            total_elements += target_f32.numel()
                            target_mags = torch.norm(target_f32, p=2, dim=-1)
                            global_mags_sum += target_mags.sum().item()
                            total_tokens += target_mags.numel()
                    global_target_scale = (global_target_scale / total_elements) + 1e-8
                    global_mags_mean = (global_mags_sum / total_tokens) + 1e-8
                    
                    for micro_start in range(0, batch_act.size(0), args.calib_batch_size):
                        act_c_m = batch_act_c[micro_start:micro_start+args.calib_batch_size]
                        act_n_m = batch_act_n[micro_start:micro_start+args.calib_batch_size]
                        act_m = (1.0 - gamma_l) * act_n_m + gamma_l * act_c_m
                        tgt_m = batch_tgt[micro_start:micro_start+args.calib_batch_size]
                        
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            output_mixed = activation(svd_layer(act_m))
                            output_clean = activation(svd_layer(act_c_m))
                            with torch.no_grad():
                                target = activation(tgt_m)
                                target_f32 = target.float()
                                target_mags = torch.norm(target_f32, p=2, dim=-1)
                                if args.loss_cos_type == 'weighted':
                                    mag_weights = target_mags / global_mags_mean
                                else:
                                    mag_weights = torch.ones_like(target_mags)
                            
                            capacity_factor = svd_layer.u_parameter.size(1) / min(svd_layer.u_parameter.size(0), svd_layer.vt_parameter.size(1))
                            lambda_l = 1.0 * depth_factor * capacity_factor
                            
                            micro_loss_mixed = loss_fn(output_mixed.float(), target_f32, mag_weights, global_target_scale)
                            micro_loss_clean = loss_fn(output_clean.float(), target_f32, mag_weights, global_target_scale)
                            micro_loss = micro_loss_mixed + lambda_l * micro_loss_clean
                        
                        (micro_loss * (act_m.size(0) / batch_act.size(0))).backward()
                        loss_accum += micro_loss.item() * (act_m.size(0) / batch_act.size(0))
                        
                    torch.nn.utils.clip_grad_norm_(svd_layer.parameters(), max_norm=5.0)
                    optimizer.step()
                    epoch_loss += loss_accum
                scheduler.step()
                epoch_pbar.set_postfix({'loss': f"{epoch_loss/len(pre_sliced_batches):.4f}"})
            
            svd_layer.eval().bfloat16()
            replace_module_by_name(layer, relative_name, svd_layer)
            
            del svd_layer, module, W, U, S, VT, cpu_inputs, cpu_targets, pre_sliced_batches, imp_weights, optimizer, loss_fn, scheduler
            if 'teacher_module' in locals(): del teacher_module
            gc.collect()
            try: ctypes.CDLL("libc.so.6").malloc_trim(0)
            except: pass
            torch.cuda.empty_cache()

        elif len(group) == 3 and "q_proj" in group[0] and "k_proj" in group[1] and "v_proj" in group[2]:
            # Joint optimization for Q, K, and V
            name_q, name_k, name_v = group[0], group[1], group[2]
            full_q, full_k, full_v = f"{layer_name}.{name_q}", f"{layer_name}.{name_k}", f"{layer_name}.{name_v}"
            mod_q = layer.get_submodule(name_q)
            mod_k = layer.get_submodule(name_k)
            mod_v = layer.get_submodule(name_v)

            num_samples = len(clean_hidden_states)
            cpu_inputs = torch.empty((num_samples, args.seqlen, mod_q.in_features), dtype=torch.bfloat16)
            cpu_inputs_n = torch.empty((num_samples, args.seqlen, mod_q.in_features), dtype=torch.bfloat16)
            cpu_t_q = torch.empty((num_samples, args.seqlen, mod_q.out_features), dtype=torch.bfloat16)
            cpu_t_k = torch.empty((num_samples, args.seqlen, mod_k.out_features), dtype=torch.bfloat16)
            cpu_t_v = torch.empty((num_samples, args.seqlen, mod_v.out_features), dtype=torch.bfloat16)
            
            hook_state_in = {"idx": 0}
            hook_state_q = {"idx": 0}
            hook_state_k = {"idx": 0}
            hook_state_v = {"idx": 0}

            def get_input_hook():
                def hook(mod, inp, out):
                    inp_tensor = inp[0].detach()
                    if inp_tensor.dim() == 2:
                        inp_tensor = inp_tensor.reshape(1, args.seqlen, -1)
                    cpu_inputs[hook_state_in["idx"]] = inp_tensor.cpu().bfloat16()[0]
                    hook_state_in["idx"] += 1
                return hook

            hook_state_in_n = {"idx": 0}
            def get_input_hook_n():
                def hook(mod, inp, out):
                    inp_tensor = inp[0].detach()
                    if inp_tensor.dim() == 2:
                        inp_tensor = inp_tensor.reshape(1, args.seqlen, -1)
                    cpu_inputs_n[hook_state_in_n["idx"]] = inp_tensor.cpu().bfloat16()[0]
                    hook_state_in_n["idx"] += 1
                return hook

            def get_output_hook_q():
                def hook(mod, inp, out):
                    out_tensor = out.detach()
                    if out_tensor.dim() == 2: 
                        out_tensor = out_tensor.reshape(1, args.seqlen, -1)
                    cpu_t_q[hook_state_q["idx"]] = out_tensor.cpu().bfloat16()[0]
                    hook_state_q["idx"] += 1
                return hook

            def get_output_hook_k():
                def hook(mod, inp, out):
                    out_tensor = out.detach()
                    if out_tensor.dim() == 2: 
                        out_tensor = out_tensor.reshape(1, args.seqlen, -1)
                    cpu_t_k[hook_state_k["idx"]] = out_tensor.cpu().bfloat16()[0]
                    hook_state_k["idx"] += 1
                return hook

            def get_output_hook_v():
                def hook(mod, inp, out):
                    out_tensor = out.detach()
                    if out_tensor.dim() == 2: 
                        out_tensor = out_tensor.reshape(1, args.seqlen, -1)
                    cpu_t_v[hook_state_v["idx"]] = out_tensor.cpu().bfloat16()[0]
                    hook_state_v["idx"] += 1
                return hook

            hook_handle = mod_q.register_forward_hook(get_input_hook())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    batch_hidden = clean_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = layer(batch_hidden, *current_args, **current_kwargs) 
            hook_handle.remove()

            hook_handle = mod_q.register_forward_hook(get_input_hook_n())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(noisy_hidden_states)):
                    batch_hidden = noisy_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = layer(batch_hidden, *current_args, **current_kwargs) 
            hook_handle.remove()

            teacher_q = teacher_layer.get_submodule(name_q)
            teacher_k = teacher_layer.get_submodule(name_k)
            teacher_v = teacher_layer.get_submodule(name_v)
            h_q = teacher_q.register_forward_hook(get_output_hook_q())
            h_k = teacher_k.register_forward_hook(get_output_hook_k())
            h_v = teacher_v.register_forward_hook(get_output_hook_v())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    batch_hidden = clean_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = teacher_layer(batch_hidden, *current_args, **current_kwargs) 
            h_q.remove()
            h_k.remove()
            h_v.remove()

            def create_svd_layer(mod, name):
                mod.to(DEVICE).float()
                W = mod.weight.data.clone().to(DEVICE)
                b = mod.bias.data.clone().to(DEVICE) if getattr(mod, 'bias', None) is not None else None
                out_f, in_f = W.shape
                
                full_mod_name = f"{layer_name}.{name}"
                lr = resolve_dynamic_rank(full_mod_name, in_f, out_f, dynamic_ranks, args.ratio, args.seqlen)
                    
                print(f"Compressing {full_mod_name} | Dims: ({out_f}, {in_f}) | Low rank: {lr}")
                U, S, VT = torch.linalg.svd(W, full_matrices=False)
                s_sqrt = torch.diag(torch.sqrt(S))
                return SVDLinearLayer(
                    vt_parameter=torch.matmul(s_sqrt[:lr, :lr], VT[:lr, :]),
                    u_parameter=torch.matmul(U[:, :lr], s_sqrt[:lr, :lr]), bias=b
                ).to(DEVICE).train()

            svd_q = create_svd_layer(mod_q, name_q)
            svd_k = create_svd_layer(mod_k, name_k)
            svd_v = create_svd_layer(mod_v, name_v)

            optimizer = torch.optim.AdamW(list(svd_q.parameters()) + list(svd_k.parameters()) + list(svd_v.parameters()), lr=5e-4, weight_decay=0.0, fused=True)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.gradient_epochs, eta_min=1e-6)
            
            current_alpha = args.default_alpha
            current_mse_weights = None

            loss_fn = FastHybridLoss(alpha=current_alpha, weights=current_mse_weights).to(DEVICE)
            
            num_samples = cpu_inputs.size(0)
            pre_sliced = [{'inp_c': cpu_inputs[i:i+args.calib_eff_batch_size], 'inp_n': cpu_inputs_n[i:i+args.calib_eff_batch_size], 
                           't_q': cpu_t_q[i:i+args.calib_eff_batch_size],
                           't_k': cpu_t_k[i:i+args.calib_eff_batch_size],
                           't_v': cpu_t_v[i:i+args.calib_eff_batch_size]} 
                          for i in range(0, num_samples, args.calib_eff_batch_size)]

            num_heads = model.config.num_attention_heads
            num_kv_heads = getattr(model.config, 'num_key_value_heads', num_heads)
            hidden_size = model.config.hidden_size
            head_dim = hidden_size // num_heads

            # cos/sin are identical for all samples (position-only, not content-dependent)
            pe = layer_kwargs[0].get('position_embeddings')
            if pe is not None:
                cos, sin = pe[0].to(DEVICE), pe[1].to(DEVICE)
            elif hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'rotary_emb'):
                # fallback: recompute from position_ids
                position_ids = layer_kwargs[0]['position_ids'].to(DEVICE)
                dummy = torch.zeros(1, args.seqlen, mod_q.out_features, device=DEVICE)
                cos, sin = layer.self_attn.rotary_emb(dummy, position_ids)
            else:
                # No positional embeddings (e.g. OPT) — skip RoPE entirely
                cos, sin = None, None

            attn_mask = layer_kwargs[0].get('attention_mask')
            if attn_mask is not None:
                attn_mask = attn_mask[0:1].to(DEVICE)

            def compute_qkv_states(q, k, v, cos, sin, num_h, num_kv_h, h_dim, bsz, seqlen):
                q_states = q.view(bsz, seqlen, num_h, h_dim).transpose(1, 2)
                k_states = k.view(bsz, seqlen, num_kv_h, h_dim).transpose(1, 2)
                v_states = v.view(bsz, seqlen, num_kv_h, h_dim).transpose(1, 2)
                
                # Apply RoPE only when positional embeddings exist
                if cos is not None and sin is not None:
                    q_states, k_states = apply_rotary_pos_emb(q_states, k_states, cos, sin)
                
                if num_kv_h != num_h:
                    k_states = k_states.repeat_interleave(num_h // num_kv_h, dim=1)
                    v_states = v_states.repeat_interleave(num_h // num_kv_h, dim=1)
                
                return q_states, k_states, v_states

            epoch_pbar = tqdm(range(args.gradient_epochs), desc=f"Optimizing Q,K,V ({name_q}, {name_k}, {name_v})", leave=False)
            for epoch in epoch_pbar:
                gamma_l = 1.0 - (epoch / max(1, args.gradient_epochs - 1))
                epoch_loss = 0
                for b_idx in torch.randperm(len(pre_sliced)).tolist():
                    b_data = pre_sliced[b_idx]
                    batch_act_c = b_data['inp_c'].to(DEVICE, non_blocking=True)
                    batch_act_n = b_data['inp_n'].to(DEVICE, non_blocking=True)
                    tgt_q = b_data['t_q'].to(DEVICE, non_blocking=True)
                    tgt_k = b_data['t_k'].to(DEVICE, non_blocking=True)
                    tgt_v = b_data['t_v'].to(DEVICE, non_blocking=True)
                    
                    optimizer.zero_grad(set_to_none=True)
                    loss_accum = 0
                    
                    for micro_start in range(0, batch_act.size(0), args.calib_batch_size):
                        act_c_m = batch_act_c[micro_start:micro_start+args.calib_batch_size]
                        act_n_m = batch_act_n[micro_start:micro_start+args.calib_batch_size]
                        act_m = (1.0 - gamma_l) * act_n_m + gamma_l * act_c_m
                        tgt_q_m = tgt_q[micro_start:micro_start+args.calib_batch_size]
                        tgt_k_m = tgt_k[micro_start:micro_start+args.calib_batch_size]
                        tgt_v_m = tgt_v[micro_start:micro_start+args.calib_batch_size]
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            out_q = svd_q(act_m).float()
                            out_k = svd_k(act_m).float()
                            out_v = svd_v(act_m).float()
                            
                            out_q_c = svd_q(act_c_m).float()
                            out_k_c = svd_k(act_c_m).float()
                            out_v_c = svd_v(act_c_m).float()
                            
                            tgt_q_f = tgt_q_m.float()
                            tgt_k_f = tgt_k_m.float()
                            tgt_v_f = tgt_v_m.float()
                            
                            with torch.no_grad():
                                t_q_st, t_k_st, t_v_st = compute_qkv_states(tgt_q_f, tgt_k_f, tgt_v_f, cos, sin, num_heads, num_kv_heads, head_dim, act_m.size(0), args.seqlen)
                                if attn_mask is not None: target = F.scaled_dot_product_attention(t_q_st, t_k_st, t_v_st, attn_mask=attn_mask)
                                else: target = F.scaled_dot_product_attention(t_q_st, t_k_st, t_v_st, is_causal=True)

                                target_f32 = target.float()
                                target_mags = torch.norm(target_f32, p=2, dim=-1)
                                if args.loss_cos_type == 'weighted': mag_weights = target_mags / (target_mags.mean() + 1e-8)
                                else: mag_weights = torch.ones_like(target_mags)
                                target_scale = (target_f32 ** 2).mean() + 1e-8

                            s_q_st, s_k_st, s_v_st = compute_qkv_states(out_q, out_k, out_v, cos, sin, num_heads, num_kv_heads, head_dim, act_m.size(0), args.seqlen)
                            if attn_mask is not None: student_attn_out_mixed = F.scaled_dot_product_attention(s_q_st, s_k_st, s_v_st, attn_mask=attn_mask)
                            else: student_attn_out_mixed = F.scaled_dot_product_attention(s_q_st, s_k_st, s_v_st, is_causal=True)

                            s_q_st_c, s_k_st_c, s_v_st_c = compute_qkv_states(out_q_c, out_k_c, out_v_c, cos, sin, num_heads, num_kv_heads, head_dim, act_m.size(0), args.seqlen)
                            if attn_mask is not None: student_attn_out_clean = F.scaled_dot_product_attention(s_q_st_c, s_k_st_c, s_v_st_c, attn_mask=attn_mask)
                            else: student_attn_out_clean = F.scaled_dot_product_attention(s_q_st_c, s_k_st_c, s_v_st_c, is_causal=True)

                            capacity_factor = svd_q.u_parameter.size(1) / min(svd_q.u_parameter.size(0), svd_q.vt_parameter.size(1))
                            lambda_l = 1.0 * depth_factor * capacity_factor

                            micro_loss_mixed = loss_fn(student_attn_out_mixed.float(), target_f32, mag_weights, target_scale)
                            micro_loss_clean = loss_fn(student_attn_out_clean.float(), target_f32, mag_weights, target_scale)
                            micro_loss = micro_loss_mixed + lambda_l * micro_loss_clean
                        
                        (micro_loss * (act_m.size(0) / batch_act.size(0))).backward()
                        loss_accum += micro_loss.item() * (act_m.size(0) / batch_act.size(0))
                    
                    torch.nn.utils.clip_grad_norm_(list(svd_q.parameters()) + list(svd_k.parameters()) + list(svd_v.parameters()), max_norm=5.0)
                    optimizer.step()
                    epoch_loss += loss_accum
                
                scheduler.step()
                epoch_pbar.set_postfix({'loss': f"{epoch_loss/len(pre_sliced):.4f}"})
            
            svd_q.eval().bfloat16()
            svd_k.eval().bfloat16()
            svd_v.eval().bfloat16()
            replace_module_by_name(layer, name_q, svd_q)
            replace_module_by_name(layer, name_k, svd_k)
            replace_module_by_name(layer, name_v, svd_v)
            
            del svd_q, svd_k, svd_v, mod_q, mod_k, mod_v, cpu_inputs, cpu_t_q, cpu_t_k, cpu_t_v, pre_sliced, optimizer, loss_fn, scheduler
            del teacher_q, teacher_k, teacher_v, target, target_f32, target_mags, mag_weights, target_scale
            gc.collect()
            try: ctypes.CDLL("libc.so.6").malloc_trim(0)
            except: pass
            torch.cuda.empty_cache()

        elif len(group) == 1 and "query_key_value" in group[0]:
            # --- Pythia / GPT-NeoX QKV Separation ---
            relative_name = group[0]
            full_name = f"{layer_name}.{relative_name}"
            module = layer.get_submodule(relative_name)

            layer_activations = []
            layer_activations_n = []
            layer_targets = []
            
            def get_input_hook():
                def hook(mod, inp, out):
                    inp_tensor = inp[0].detach().cpu()
                    if inp_tensor.dim() == 2: inp_tensor = inp_tensor.reshape(1, args.seqlen, -1)
                    layer_activations.append(inp_tensor.bfloat16())
                return hook

            def get_output_hook():
                def hook(mod, inp, out):
                    out_tensor = out.detach().cpu()
                    if out_tensor.dim() == 2: out_tensor = out_tensor.reshape(1, args.seqlen, -1)
                    layer_targets.append(out_tensor.bfloat16()) 
                return hook

            hook_handle = module.register_forward_hook(get_input_hook())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    batch_hidden = clean_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = layer(batch_hidden, *current_args, **current_kwargs) 
            hook_handle.remove()

            hook_handle = module.register_forward_hook(get_input_hook_n())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(noisy_hidden_states)):
                    batch_hidden = noisy_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = layer(batch_hidden, *current_args, **current_kwargs) 
            hook_handle.remove()

            teacher_module = teacher_layer.get_submodule(relative_name)
            hook_handle = teacher_module.register_forward_hook(get_output_hook())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    batch_hidden = clean_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = teacher_layer(batch_hidden, *current_args, **current_kwargs) 
            hook_handle.remove()
            
            cpu_inputs = torch.cat(layer_activations, dim=0).pin_memory()
            cpu_targets = torch.cat(layer_targets, dim=0).pin_memory()
            del layer_activations, layer_targets

            num_heads = model.config.num_attention_heads
            hidden_size = model.config.hidden_size
            head_size = hidden_size // num_heads

            # De-interleave teacher targets: [batch, seq, num_heads, 3, head_size]
            b_s, s_s = cpu_targets.shape[0], cpu_targets.shape[1]
            reshaped_targets = cpu_targets.view(b_s, s_s, num_heads, 3, head_size)
            tgt_q = reshaped_targets[:, :, :, 0, :].reshape(b_s, s_s, hidden_size)
            tgt_k = reshaped_targets[:, :, :, 1, :].reshape(b_s, s_s, hidden_size)
            tgt_v = reshaped_targets[:, :, :, 2, :].reshape(b_s, s_s, hidden_size)

            # Separate weights
            module.to(DEVICE).float()
            W = module.weight.data.clone().to(DEVICE)
            # W shape is [3 * hidden, hidden]. Reshape to [num_heads, 3, head_size, hidden]
            W_reshaped = W.view(num_heads, 3, head_size, hidden_size)
            W_q = W_reshaped[:, 0, :, :].reshape(hidden_size, hidden_size)
            W_k = W_reshaped[:, 1, :, :].reshape(hidden_size, hidden_size)
            W_v = W_reshaped[:, 2, :, :].reshape(hidden_size, hidden_size)

            b_q = b_k = b_v = None
            if getattr(module, 'bias', None) is not None:
                b = module.bias.data.clone().to(DEVICE)
                b_reshaped = b.view(num_heads, 3, head_size)
                b_q = b_reshaped[:, 0, :].reshape(hidden_size)
                b_k = b_reshaped[:, 1, :].reshape(hidden_size)
                b_v = b_reshaped[:, 2, :].reshape(hidden_size)

            def create_svd(W_part, b_part):
                out_f, in_f = W_part.shape
                lr_orig = resolve_dynamic_rank(full_name, in_f, out_f * 3, dynamic_ranks, args.ratio, args.seqlen)
                lr = max(1, lr_orig * 2 // 3)
                    
                U, S, VT = torch.linalg.svd(W_part, full_matrices=False)
                s_sqrt = torch.diag(torch.sqrt(S))
                return SVDLinearLayer(
                    vt_parameter=torch.matmul(s_sqrt[:lr, :lr], VT[:lr, :]),
                    u_parameter=torch.matmul(U[:, :lr], s_sqrt[:lr, :lr]),
                    bias=b_part,
                ).to(DEVICE).train()

            svd_q = create_svd(W_q, b_q)
            svd_k = create_svd(W_k, b_k)
            svd_v = create_svd(W_v, b_v)

            optimizer = torch.optim.AdamW(list(svd_q.parameters()) + list(svd_k.parameters()) + list(svd_v.parameters()), lr=5e-4, weight_decay=0.0, fused=True)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.gradient_epochs, eta_min=1e-6)
            loss_fn_qk = FastHybridLoss(alpha=args.qk_alpha, weights=None).to(DEVICE)
            loss_fn_v = FastHybridLoss(alpha=args.default_alpha, weights=None).to(DEVICE)

            num_samples = cpu_inputs.size(0)
            pre_sliced = [{'inp_c': cpu_inputs[i:i+args.calib_eff_batch_size], 'inp_n': cpu_inputs_n[i:i+args.calib_eff_batch_size], 
                           't_q': tgt_q[i:i+args.calib_eff_batch_size].to(DEVICE, non_blocking=True),
                           't_k': tgt_k[i:i+args.calib_eff_batch_size].to(DEVICE, non_blocking=True),
                           't_v': tgt_v[i:i+args.calib_eff_batch_size].to(DEVICE, non_blocking=True)} 
                          for i in range(0, num_samples, args.calib_eff_batch_size)]

            epoch_pbar = tqdm(range(args.gradient_epochs), desc=f"Optimizing separated QKV {relative_name}", leave=False)
            for epoch in epoch_pbar:
                gamma_l = 1.0 - (epoch / max(1, args.gradient_epochs - 1))
                epoch_loss = 0
                for b_idx in torch.randperm(len(pre_sliced)).tolist():
                    b_data = pre_sliced[b_idx]
                    batch_act_c = b_data['inp_c'].to(DEVICE, non_blocking=True)
                    batch_act_n = b_data['inp_n'].to(DEVICE, non_blocking=True)
                    t_q, t_k, t_v = b_data['t_q'], b_data['t_k'], b_data['t_v']

                    optimizer.zero_grad(set_to_none=True)
                    loss_accum = 0
                    
                    global_scale_q, global_scale_k, global_scale_v = 0.0, 0.0, 0.0
                    global_mags_q, global_mags_k, global_mags_v = 0.0, 0.0, 0.0
                    total_elem = 0
                    total_tok = 0
                    with torch.no_grad():
                        for micro_start in range(0, batch_act.size(0), args.calib_batch_size):
                            t_q_m = t_q[micro_start:micro_start+args.calib_batch_size].float()
                            t_k_m = t_k[micro_start:micro_start+args.calib_batch_size].float()
                            t_v_m = t_v[micro_start:micro_start+args.calib_batch_size].float()
                            
                            global_scale_q += (t_q_m ** 2).sum().item()
                            global_scale_k += (t_k_m ** 2).sum().item()
                            global_scale_v += (t_v_m ** 2).sum().item()
                            total_elem += t_q_m.numel()
                            
                            global_mags_q += torch.norm(t_q_m, p=2, dim=-1).sum().item()
                            global_mags_k += torch.norm(t_k_m, p=2, dim=-1).sum().item()
                            global_mags_v += torch.norm(t_v_m, p=2, dim=-1).sum().item()
                            total_tok += t_q_m.numel() // t_q_m.size(-1)

                    global_scale_q = (global_scale_q / total_elem) + 1e-8
                    global_scale_k = (global_scale_k / total_elem) + 1e-8
                    global_scale_v = (global_scale_v / total_elem) + 1e-8
                    global_mags_mean_q = (global_mags_q / total_tok) + 1e-8
                    global_mags_mean_k = (global_mags_k / total_tok) + 1e-8
                    global_mags_mean_v = (global_mags_v / total_tok) + 1e-8
                    
                    for micro_start in range(0, batch_act.size(0), args.calib_batch_size):
                        act_c_m = batch_act_c[micro_start:micro_start+args.calib_batch_size]
                        act_n_m = batch_act_n[micro_start:micro_start+args.calib_batch_size]
                        act_m = (1.0 - gamma_l) * act_n_m + gamma_l * act_c_m
                        t_q_m = t_q[micro_start:micro_start+args.calib_batch_size]
                        t_k_m = t_k[micro_start:micro_start+args.calib_batch_size]
                        t_v_m = t_v[micro_start:micro_start+args.calib_batch_size]
                        
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            out_q = svd_q(act_m)
                            out_k = svd_k(act_m)
                            out_v = svd_v(act_m)
                            
                            def compute_loss(out, tgt, cur_loss_fn, global_mags_mean, global_scale):
                                target_f32 = tgt.float()
                                with torch.no_grad():
                                    target_mags = torch.norm(target_f32, p=2, dim=-1)
                                    if args.loss_cos_type == 'weighted':
                                        mag_weights = target_mags / global_mags_mean
                                    else:
                                        mag_weights = torch.ones_like(target_mags)
                                return cur_loss_fn(out.float(), target_f32, mag_weights, global_scale)

                            micro_loss = compute_loss(out_q, t_q_m, loss_fn_qk, global_mags_mean_q, global_scale_q) + \
                                         compute_loss(out_k, t_k_m, loss_fn_qk, global_mags_mean_k, global_scale_k) + \
                                         compute_loss(out_v, t_v_m, loss_fn_v, global_mags_mean_v, global_scale_v)

                        (micro_loss * (act_m.size(0) / batch_act.size(0))).backward()
                        loss_accum += micro_loss.item() * (act_m.size(0) / batch_act.size(0))

                    torch.nn.utils.clip_grad_norm_(list(svd_q.parameters()) + list(svd_k.parameters()) + list(svd_v.parameters()), max_norm=5.0)
                    optimizer.step()
                    epoch_loss += loss_accum

                scheduler.step()
                epoch_pbar.set_postfix({'loss': f"{epoch_loss/len(pre_sliced):.4f}"})

            svd_q.eval().bfloat16()
            svd_k.eval().bfloat16()
            svd_v.eval().bfloat16()

            split_qkv_module = SplitSVD_QKV(svd_q, svd_k, svd_v, num_heads, head_size).to(DEVICE)
            replace_module_by_name(layer, relative_name, split_qkv_module)
            
            del svd_q, svd_k, svd_v, module, split_qkv_module, W, W_reshaped, W_q, W_k, W_v, cpu_inputs, cpu_targets, pre_sliced, optimizer, scheduler, reshaped_targets, tgt_q, tgt_k, tgt_v
            del loss_fn_qk, loss_fn_v
            if 'teacher_module' in locals(): del teacher_module
            gc.collect()
            try: ctypes.CDLL("libc.so.6").malloc_trim(0)
            except: pass
            torch.cuda.empty_cache()

        elif len(group) == 2 and group[1] == "SPLIT_QKV":
            name_qkv = group[0]
            full_qkv = f"{layer_name}.{name_qkv}"
            mod_qkv = layer.get_submodule(name_qkv)

            num_samples = len(clean_hidden_states)
            cpu_inputs = torch.empty((num_samples, args.seqlen, mod_qkv.in_features), dtype=torch.bfloat16)
            cpu_inputs_n = torch.empty((num_samples, args.seqlen, mod_qkv.in_features), dtype=torch.bfloat16)
            cpu_t_qkv = torch.empty((num_samples, args.seqlen, mod_qkv.out_features), dtype=torch.bfloat16)
            
            hook_state_in = {"idx": 0}
            hook_state_qkv = {"idx": 0}

            def get_input_hook():
                def hook(mod, inp, out):
                    inp_tensor = inp[0].detach()
                    if inp_tensor.dim() == 2:
                        inp_tensor = inp_tensor.reshape(1, args.seqlen, -1)
                    cpu_inputs[hook_state_in["idx"]] = inp_tensor.cpu().bfloat16()[0]
                    hook_state_in["idx"] += 1
                return hook

            hook_state_in_n = {"idx": 0}
            def get_input_hook_n():
                def hook(mod, inp, out):
                    inp_tensor = inp[0].detach()
                    if inp_tensor.dim() == 2:
                        inp_tensor = inp_tensor.reshape(1, args.seqlen, -1)
                    cpu_inputs_n[hook_state_in_n["idx"]] = inp_tensor.cpu().bfloat16()[0]
                    hook_state_in_n["idx"] += 1
                return hook

            def get_output_hook_qkv():
                def hook(mod, inp, out):
                    out_tensor = out.detach()
                    if out_tensor.dim() == 2: 
                        out_tensor = out_tensor.reshape(1, args.seqlen, -1)
                    cpu_t_qkv[hook_state_qkv["idx"]] = out_tensor.cpu().bfloat16()[0]
                    hook_state_qkv["idx"] += 1
                return hook

            hook_handle = mod_qkv.register_forward_hook(get_input_hook())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    batch_hidden = clean_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = layer(batch_hidden, *current_args, **current_kwargs) 
            hook_handle.remove()

            hook_handle = mod_qkv.register_forward_hook(get_input_hook_n())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(noisy_hidden_states)):
                    batch_hidden = noisy_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = layer(batch_hidden, *current_args, **current_kwargs) 
            hook_handle.remove()

            teacher_qkv = teacher_layer.get_submodule(name_qkv)
            h_qkv = teacher_qkv.register_forward_hook(get_output_hook_qkv())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    batch_hidden = clean_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = teacher_layer(batch_hidden, *current_args, **current_kwargs) 
            h_qkv.remove()

            num_heads = model.config.num_attention_heads
            hidden_size = model.config.hidden_size
            head_dim = hidden_size // num_heads
            num_kv_heads = getattr(model.config, 'num_key_value_heads', num_heads)

            W_qkv = mod_qkv.weight.data.clone().to(DEVICE).float()
            b_qkv = mod_qkv.bias.data.clone().to(DEVICE).float() if getattr(mod_qkv, 'bias', None) is not None else None
            
            W_reshaped = W_qkv.view(num_heads, 3, head_dim, -1)
            W_q = W_reshaped[:, 0, :, :].reshape(num_heads * head_dim, -1)
            W_k = W_reshaped[:, 1, :, :].reshape(num_heads * head_dim, -1)
            W_v = W_reshaped[:, 2, :, :].reshape(num_heads * head_dim, -1)

            if b_qkv is not None:
                b_reshaped = b_qkv.view(num_heads, 3, head_dim)
                b_q = b_reshaped[:, 0, :].reshape(num_heads * head_dim)
                b_k = b_reshaped[:, 1, :].reshape(num_heads * head_dim)
                b_v = b_reshaped[:, 2, :].reshape(num_heads * head_dim)
            else:
                b_q = b_k = b_v = None

            def create_svd_layer_from_W(W_part, b_part, part_name):
                out_f, in_f = W_part.shape
                lr_orig = resolve_dynamic_rank(full_qkv, in_f, out_f * 3, dynamic_ranks, args.ratio, args.seqlen)
                lr = max(1, lr_orig * 2 // 3)
                    
                print(f"Compressing {full_qkv} part {part_name} | Dims: ({out_f}, {in_f}) | Low rank: {lr}")
                U, S, VT = torch.linalg.svd(W_part, full_matrices=False)
                s_sqrt = torch.diag(torch.sqrt(S))
                return SVDLinearLayer(
                    vt_parameter=torch.matmul(s_sqrt[:lr, :lr], VT[:lr, :]),
                    u_parameter=torch.matmul(U[:, :lr], s_sqrt[:lr, :lr]), bias=b_part
                ).to(DEVICE).train()

            svd_q = create_svd_layer_from_W(W_q, b_q, "q_proj")
            svd_k = create_svd_layer_from_W(W_k, b_k, "k_proj")
            svd_v = create_svd_layer_from_W(W_v, b_v, "v_proj")

            optimizer = torch.optim.AdamW(list(svd_q.parameters()) + list(svd_k.parameters()) + list(svd_v.parameters()), lr=5e-4, weight_decay=0.0, fused=True)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.gradient_epochs, eta_min=1e-6)
            loss_fn = FastHybridLoss(alpha=args.default_alpha, weights=None).to(DEVICE)
            
            t_reshaped = cpu_t_qkv.view(num_samples, args.seqlen, num_heads, 3, head_dim)
            cpu_t_q = t_reshaped[:, :, :, 0, :].reshape(num_samples, args.seqlen, num_heads * head_dim)
            cpu_t_k = t_reshaped[:, :, :, 1, :].reshape(num_samples, args.seqlen, num_heads * head_dim)
            cpu_t_v = t_reshaped[:, :, :, 2, :].reshape(num_samples, args.seqlen, num_heads * head_dim)

            pre_sliced = [{'inp_c': cpu_inputs[i:i+args.calib_eff_batch_size], 'inp_n': cpu_inputs_n[i:i+args.calib_eff_batch_size], 
                           't_q': cpu_t_q[i:i+args.calib_eff_batch_size],
                           't_k': cpu_t_k[i:i+args.calib_eff_batch_size],
                           't_v': cpu_t_v[i:i+args.calib_eff_batch_size]} 
                          for i in range(0, num_samples, args.calib_eff_batch_size)]

            pe = layer_kwargs[0].get('position_embeddings')
            if pe is not None:
                cos, sin = pe[0].to(DEVICE), pe[1].to(DEVICE)
            else:
                position_ids = layer_kwargs[0]['position_ids'].to(DEVICE)
                dummy = torch.zeros(1, args.seqlen, num_heads * head_dim, device=DEVICE)
                cos, sin = layer.self_attn.rotary_emb(dummy, position_ids)

            attn_mask = layer_kwargs[0].get('attention_mask')
            if attn_mask is not None:
                attn_mask = attn_mask[0:1].to(DEVICE)

            def compute_qkv_states(q, k, v, cos, sin, num_h, num_kv_h, h_dim, bsz, seqlen):
                q_states = q.view(bsz, seqlen, num_h, h_dim).transpose(1, 2)
                k_states = k.view(bsz, seqlen, num_kv_h, h_dim).transpose(1, 2)
                v_states = v.view(bsz, seqlen, num_kv_h, h_dim).transpose(1, 2)
                q_states, k_states = apply_rotary_pos_emb(q_states, k_states, cos, sin)
                if num_kv_h != num_h:
                    k_states = k_states.repeat_interleave(num_h // num_kv_h, dim=1)
                    v_states = v_states.repeat_interleave(num_h // num_kv_h, dim=1)
                return q_states, k_states, v_states

            epoch_pbar = tqdm(range(args.gradient_epochs), desc=f"Optimizing Split QKV ({name_qkv})", leave=False)
            for epoch in epoch_pbar:
                gamma_l = 1.0 - (epoch / max(1, args.gradient_epochs - 1))
                epoch_loss = 0
                for b_idx in torch.randperm(len(pre_sliced)).tolist():
                    b_data = pre_sliced[b_idx]
                    batch_act_c = b_data['inp_c'].to(DEVICE, non_blocking=True)
                    batch_act_n = b_data['inp_n'].to(DEVICE, non_blocking=True)
                    tgt_q = b_data['t_q'].to(DEVICE, non_blocking=True)
                    tgt_k = b_data['t_k'].to(DEVICE, non_blocking=True)
                    tgt_v = b_data['t_v'].to(DEVICE, non_blocking=True)
                    
                    optimizer.zero_grad(set_to_none=True)
                    loss_accum = 0
                    
                    global_target_scale = 0.0
                    global_mags_sum = 0.0
                    total_elements = 0
                    total_tokens = 0
                    with torch.no_grad():
                        for micro_start in range(0, batch_act.size(0), args.calib_batch_size):
                            tgt_q_m = tgt_q[micro_start:micro_start+args.calib_batch_size].float()
                            tgt_k_m = tgt_k[micro_start:micro_start+args.calib_batch_size].float()
                            tgt_v_m = tgt_v[micro_start:micro_start+args.calib_batch_size].float()
                            t_q_st, t_k_st, t_v_st = compute_qkv_states(tgt_q_m, tgt_k_m, tgt_v_m, cos, sin, num_heads, num_kv_heads, head_dim, tgt_q_m.size(0), args.seqlen)
                            if attn_mask is not None:
                                target_m = F.scaled_dot_product_attention(t_q_st, t_k_st, t_v_st, attn_mask=attn_mask)
                            else:
                                target_m = F.scaled_dot_product_attention(t_q_st, t_k_st, t_v_st, is_causal=True)
                            target_f32 = target_m.float()
                            
                            global_target_scale += (target_f32 ** 2).sum().item()
                            total_elements += target_f32.numel()
                            target_mags = torch.norm(target_f32, p=2, dim=-1)
                            global_mags_sum += target_mags.sum().item()
                            total_tokens += target_mags.numel()
                    global_target_scale = (global_target_scale / total_elements) + 1e-8
                    global_mags_mean = (global_mags_sum / total_tokens) + 1e-8
                    
                    for micro_start in range(0, batch_act.size(0), args.calib_batch_size):
                        act_c_m = batch_act_c[micro_start:micro_start+args.calib_batch_size]
                        act_n_m = batch_act_n[micro_start:micro_start+args.calib_batch_size]
                        act_m = (1.0 - gamma_l) * act_n_m + gamma_l * act_c_m
                        tgt_q_m = tgt_q[micro_start:micro_start+args.calib_batch_size]
                        tgt_k_m = tgt_k[micro_start:micro_start+args.calib_batch_size]
                        tgt_v_m = tgt_v[micro_start:micro_start+args.calib_batch_size]
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            out_q = svd_q(act_m).float()
                            out_k = svd_k(act_m).float()
                            out_v = svd_v(act_m).float()
                            tgt_q_f = tgt_q_m.float()
                            tgt_k_f = tgt_k_m.float()
                            tgt_v_f = tgt_v_m.float()
                            
                            with torch.no_grad():
                                t_q_st, t_k_st, t_v_st = compute_qkv_states(tgt_q_f, tgt_k_f, tgt_v_f, cos, sin, num_heads, num_kv_heads, head_dim, act_m.size(0), args.seqlen)
                                if attn_mask is not None:
                                    target = F.scaled_dot_product_attention(t_q_st, t_k_st, t_v_st, attn_mask=attn_mask)
                                else:
                                    target = F.scaled_dot_product_attention(t_q_st, t_k_st, t_v_st, is_causal=True)
                                target_f32 = target.float()
                                target_mags = torch.norm(target_f32, p=2, dim=-1)
                                if args.loss_cos_type == 'weighted':
                                    mag_weights = target_mags / global_mags_mean
                                else:
                                    mag_weights = torch.ones_like(target_mags)
                                target_scale = global_target_scale

                            s_q_st, s_k_st, s_v_st = compute_qkv_states(out_q, out_k, out_v, cos, sin, num_heads, num_kv_heads, head_dim, act_m.size(0), args.seqlen)
                            if attn_mask is not None:
                                student_attn_out = F.scaled_dot_product_attention(s_q_st, s_k_st, s_v_st, attn_mask=attn_mask)
                            else:
                                student_attn_out = F.scaled_dot_product_attention(s_q_st, s_k_st, s_v_st, is_causal=True)
                            micro_loss = loss_fn(student_attn_out.float(), target_f32, mag_weights, target_scale)
                        
                        (micro_loss * (act_m.size(0) / batch_act.size(0))).backward()
                        loss_accum += micro_loss.item() * (act_m.size(0) / batch_act.size(0))
                    
                    torch.nn.utils.clip_grad_norm_(list(svd_q.parameters()) + list(svd_k.parameters()) + list(svd_v.parameters()), max_norm=5.0)
                    optimizer.step()
                    epoch_loss += loss_accum
                
                scheduler.step()
                epoch_pbar.set_postfix({'loss': f"{epoch_loss/len(pre_sliced):.4f}"})
            
            svd_q.eval().bfloat16()
            svd_k.eval().bfloat16()
            svd_v.eval().bfloat16()
            
            svd_layer = SplitSVD_QKV(svd_q, svd_k, svd_v, num_heads, head_dim)
            replace_module_by_name(layer, name_qkv, svd_layer)
            
            del svd_q, svd_k, svd_v, mod_qkv, cpu_inputs, cpu_t_qkv, cpu_t_q, cpu_t_k, cpu_t_v, pre_sliced, optimizer, loss_fn, scheduler
            del W_qkv, t_reshaped
            if 'teacher_qkv' in locals(): del teacher_qkv
            if 'target' in locals(): del target
            if 'target_f32' in locals(): del target_f32
            if 'target_mags' in locals(): del target_mags
            if 'mag_weights' in locals(): del mag_weights
            if 'target_scale' in locals(): del target_scale
            if 'out_q' in locals(): del out_q
            if 'out_k' in locals(): del out_k
            if 'out_v' in locals(): del out_v
            gc.collect()
            try: ctypes.CDLL("libc.so.6").malloc_trim(0)
            except: pass
            torch.cuda.empty_cache()

        elif len(group) == 2 and group[1] == "FUSED_GATE_UP":
            # ------------------------------------------------------------------
            # Joint SwiGLU calibration for models that expose a single fused
            # gate_up_proj weight of shape [2 * intermediate, hidden].
            # We split the weight vertically in two equal halves, treat each half
            # as an independent SVD layer, optimise them jointly through the
            # SwiGLU non-linearity, and then replace the original module with a
            # FusedSVD_GateUp wrapper that concatenates their outputs.
            # ------------------------------------------------------------------
            name_fused = group[0]
            full_fused  = f"{layer_name}.{name_fused}"
            mod_fused   = layer.get_submodule(name_fused)

            num_samples = len(clean_hidden_states)
            cpu_inputs = torch.empty((num_samples, args.seqlen, mod_fused.in_features), dtype=torch.bfloat16)
            cpu_inputs_n = torch.empty((num_samples, args.seqlen, mod_fused.in_features), dtype=torch.bfloat16)

            hook_state_in = {"idx": 0}

            def get_input_hook():
                def hook(mod, inp, out):
                    inp_tensor = inp[0].detach()
                    if inp_tensor.dim() == 2:
                        inp_tensor = inp_tensor.reshape(1, args.seqlen, -1)
                    cpu_inputs[hook_state_in["idx"]] = inp_tensor.cpu().bfloat16()[0]
                    hook_state_in["idx"] += 1
                return hook

            hook_state_in_n = {"idx": 0}
            def get_input_hook_n():
                def hook(mod, inp, out):
                    inp_tensor = inp[0].detach()
                    if inp_tensor.dim() == 2:
                        inp_tensor = inp_tensor.reshape(1, args.seqlen, -1)
                    cpu_inputs_n[hook_state_in_n["idx"]] = inp_tensor.cpu().bfloat16()[0]
                    hook_state_in_n["idx"] += 1
                return hook

            hook_handle = mod_fused.register_forward_hook(get_input_hook())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    batch_hidden   = clean_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args   = move_args_to_device(layer_args[i], DEVICE)
                    _ = layer(batch_hidden, *current_args, **current_kwargs)
            hook_handle.remove()

            # Capture fused teacher target → immediately compute SwiGLU output
            intermediate = mod_fused.out_features // 2  # half of the fused dim
            cpu_t_fused  = torch.empty((num_samples, args.seqlen, intermediate), dtype=torch.bfloat16)

            teacher_fused = teacher_layer.get_submodule(name_fused)
            hook_state_fused = {"idx": 0}

            def get_teacher_fused_hook():
                def hook(mod, inp, out):
                    out_tensor = out.detach()
                    if out_tensor.dim() == 2:
                        out_tensor = out_tensor.reshape(1, args.seqlen, -1)
                    gate_t = out_tensor[..., :intermediate]
                    up_t   = out_tensor[..., intermediate:]
                    fused  = activation_fn(gate_t) * up_t
                    cpu_t_fused[hook_state_fused["idx"]] = fused.cpu().bfloat16()[0]
                    hook_state_fused["idx"] += 1
                return hook

            h_fused = teacher_fused.register_forward_hook(get_teacher_fused_hook())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    batch_hidden   = clean_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args   = move_args_to_device(layer_args[i], DEVICE)
                    _ = teacher_layer(batch_hidden, *current_args, **current_kwargs)
            h_fused.remove()

            # Split the fused weight into gate / up halves and create SVD layers
            def create_fused_svd_half(W_half, b_half, half_name):
                mod_fused.to(DEVICE).float()
                out_f, in_f = W_half.shape
                full_half_name = f"{full_fused}.{half_name}"
                lr_full = resolve_dynamic_rank(full_fused, in_f, out_f * 2, dynamic_ranks, args.ratio, args.seqlen)
                lr = max(1, lr_full // 2)
                print(f"Compressing {full_fused} | Dims: ({out_f}, {in_f}) | Low rank: {lr}")
                U, S, VT = torch.linalg.svd(W_half, full_matrices=False)
                s_sqrt = torch.diag(torch.sqrt(S))
                return SVDLinearLayer(
                    vt_parameter=torch.matmul(s_sqrt[:lr, :lr], VT[:lr, :]),
                    u_parameter=torch.matmul(U[:, :lr], s_sqrt[:lr, :lr]),
                    bias=b_half,
                ).to(DEVICE).train()

            mod_fused.to(DEVICE).float()
            W_full = mod_fused.weight.data.clone().to(DEVICE)
            W_gate = W_full[:intermediate, :]   # top half
            W_up   = W_full[intermediate:, :]   # bottom half

            b_gate = b_up = None
            if getattr(mod_fused, 'bias', None) is not None:
                b_full = mod_fused.bias.data.clone().to(DEVICE)
                b_gate = b_full[:intermediate]
                b_up   = b_full[intermediate:]

            svd_gate = create_fused_svd_half(W_gate, b_gate, "gate")
            svd_up   = create_fused_svd_half(W_up,   b_up,   "up")

            optimizer = torch.optim.AdamW(
                list(svd_gate.parameters()) + list(svd_up.parameters()),
                lr=5e-4, weight_decay=0.0, fused=True
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.gradient_epochs, eta_min=1e-6)
            loss_fn = FastHybridLoss(alpha=args.default_alpha, weights=None).to(DEVICE)

            # Rechunk along sequence dim (MLP tokens are independent)
            cpu_inputs  = rechunk_seqlen(cpu_inputs,  mlp_chunk_seqlen)
            cpu_t_fused = rechunk_seqlen(cpu_t_fused, mlp_chunk_seqlen)

            num_samples = cpu_inputs.size(0)
            pre_sliced = [
                {'inp_c': cpu_inputs[i:i+args.calib_eff_batch_size], 'inp_n': cpu_inputs_n[i:i+args.calib_eff_batch_size],
                 't_fused': cpu_t_fused[i:i+args.calib_eff_batch_size]}
                for i in range(0, num_samples, args.calib_eff_batch_size)
            ]

            epoch_pbar = tqdm(range(args.gradient_epochs),
                              desc=f"Optimizing Fused SwiGLU ({name_fused})", leave=False)
            for epoch in epoch_pbar:
                gamma_l = 1.0 - (epoch / max(1, args.gradient_epochs - 1))
                epoch_loss = 0
                for b_idx in torch.randperm(len(pre_sliced)).tolist():
                    b_data    = pre_sliced[b_idx]
                    batch_act_c = b_data['inp_c'].to(DEVICE, non_blocking=True)
                    batch_act_n = b_data['inp_n'].to(DEVICE, non_blocking=True)
                    tgt_fused = b_data['t_fused'].to(DEVICE, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    loss_accum = 0

                    global_target_scale = 0.0
                    global_mags_sum     = 0.0
                    total_elements      = 0
                    total_tokens        = 0
                    with torch.no_grad():
                        for micro_start in range(0, batch_act.size(0), args.calib_batch_size):
                            tgt_m      = tgt_fused[micro_start:micro_start+args.calib_batch_size]
                            target_f32 = tgt_m.float()
                            global_target_scale += (target_f32 ** 2).sum().item()
                            total_elements      += target_f32.numel()
                            target_mags          = torch.norm(target_f32, p=2, dim=-1)
                            global_mags_sum     += target_mags.sum().item()
                            total_tokens        += target_mags.numel()
                    global_target_scale = (global_target_scale / total_elements) + 1e-8
                    global_mags_mean    = (global_mags_sum / total_tokens) + 1e-8

                    for micro_start in range(0, batch_act.size(0), args.calib_batch_size):
                        act_c_m = batch_act_c[micro_start:micro_start+args.calib_batch_size]
                        act_n_m = batch_act_n[micro_start:micro_start+args.calib_batch_size]
                        act_m = (1.0 - gamma_l) * act_n_m + gamma_l * act_c_m
                        tgt_m = tgt_fused[micro_start:micro_start+args.calib_batch_size]

                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            out_g  = svd_gate(act_m)
                            out_u  = svd_up(act_m)
                            output = activation_fn(out_g) * out_u

                            with torch.no_grad():
                                target_f32  = tgt_m.float()
                                target_mags = torch.norm(target_f32, p=2, dim=-1)
                                if args.loss_cos_type == 'weighted':
                                    mag_weights = target_mags / global_mags_mean
                                else:
                                    mag_weights = torch.ones_like(target_mags)
                                target_scale = global_target_scale

                            micro_loss = loss_fn(output.float(), target_f32, mag_weights, target_scale)

                        (micro_loss * (act_m.size(0) / batch_act.size(0))).backward()
                        loss_accum += micro_loss.item() * (act_m.size(0) / batch_act.size(0))

                    torch.nn.utils.clip_grad_norm_(
                        list(svd_gate.parameters()) + list(svd_up.parameters()), max_norm=5.0
                    )
                    optimizer.step()
                    epoch_loss += loss_accum

                scheduler.step()
                epoch_pbar.set_postfix({'loss': f"{epoch_loss/len(pre_sliced):.4f}"})

            svd_gate.eval().bfloat16()
            svd_up.eval().bfloat16()
            fused_module = FusedSVD_GateUp(svd_gate, svd_up).to(DEVICE)
            replace_module_by_name(layer, name_fused, fused_module)

            del svd_gate, svd_up, mod_fused, fused_module, W_full, W_gate, W_up
            del cpu_inputs, cpu_t_fused, pre_sliced, optimizer, loss_fn, scheduler
            if 'teacher_fused' in locals(): del teacher_fused
            if 'target_f32'    in locals(): del target_f32
            if 'target_mags'   in locals(): del target_mags
            if 'mag_weights'   in locals(): del mag_weights
            if 'target_scale'  in locals(): del target_scale
            if 'out_g'         in locals(): del out_g
            if 'out_u'         in locals(): del out_u
            if 'output'        in locals(): del output
            gc.collect()
            try: ctypes.CDLL("libc.so.6").malloc_trim(0)
            except: pass
            torch.cuda.empty_cache()

        else:
            # Joint optimization for SwiGLU (separate gate_proj and up_proj)
            name_gate, name_up = group[0], group[1]
            full_gate, full_up = f"{layer_name}.{name_gate}", f"{layer_name}.{name_up}"
            mod_gate = layer.get_submodule(name_gate)
            mod_up = layer.get_submodule(name_up)
            
            num_samples = len(clean_hidden_states)
            cpu_inputs = torch.empty((num_samples, args.seqlen, mod_gate.in_features), dtype=torch.bfloat16)
            cpu_inputs_n = torch.empty((num_samples, args.seqlen, mod_gate.in_features), dtype=torch.bfloat16)
            
            hook_state_in = {"idx": 0}
            
            def get_input_hook():
                def hook(mod, inp, out):
                    inp_tensor = inp[0].detach()
                    if inp_tensor.dim() == 2:
                        inp_tensor = inp_tensor.reshape(1, args.seqlen, -1)
                    cpu_inputs[hook_state_in["idx"]] = inp_tensor.cpu().bfloat16()[0]
                    hook_state_in["idx"] += 1
                return hook

            hook_state_in_n = {"idx": 0}
            def get_input_hook_n():
                def hook(mod, inp, out):
                    inp_tensor = inp[0].detach()
                    if inp_tensor.dim() == 2:
                        inp_tensor = inp_tensor.reshape(1, args.seqlen, -1)
                    cpu_inputs_n[hook_state_in_n["idx"]] = inp_tensor.cpu().bfloat16()[0]
                    hook_state_in_n["idx"] += 1
                return hook

            # Get inputs
            hook_handle = mod_gate.register_forward_hook(get_input_hook())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    batch_hidden = clean_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = layer(batch_hidden, *current_args, **current_kwargs) 
            hook_handle.remove()

            hook_handle = mod_gate.register_forward_hook(get_input_hook_n())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(noisy_hidden_states)):
                    batch_hidden = noisy_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = layer(batch_hidden, *current_args, **current_kwargs) 
            hook_handle.remove()

            # Get Teacher Targets
            teacher_gate = teacher_layer.get_submodule(name_gate)
            teacher_up = teacher_layer.get_submodule(name_up)
            
            cpu_t_fused = torch.empty((num_samples, args.seqlen, mod_gate.out_features), dtype=torch.bfloat16)
            
            hook_state_fused = {"g": None, "u": None}
            def get_teacher_gate_hook():
                def hook(mod, inp, out):
                    out_tensor = out.detach()
                    if out_tensor.dim() == 2: out_tensor = out_tensor.reshape(1, args.seqlen, -1)
                    hook_state_fused["g"] = out_tensor
                return hook

            def get_teacher_up_hook():
                def hook(mod, inp, out):
                    out_tensor = out.detach()
                    if out_tensor.dim() == 2: out_tensor = out_tensor.reshape(1, args.seqlen, -1)
                    hook_state_fused["u"] = out_tensor
                return hook

            h_gate = teacher_gate.register_forward_hook(get_teacher_gate_hook())
            h_up = teacher_up.register_forward_hook(get_teacher_up_hook())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    batch_hidden = clean_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = teacher_layer(batch_hidden, *current_args, **current_kwargs) 
                    
                    tgt_g = hook_state_fused["g"]
                    tgt_u = hook_state_fused["u"]
                    
                    fused = activation_fn(tgt_g) * tgt_u
                    cpu_t_fused[i] = fused.cpu().bfloat16()[0]
                    
                    hook_state_fused["g"] = None
                    hook_state_fused["u"] = None
            h_gate.remove()
            h_up.remove()

            def create_svd_layer(mod, name):
                mod.to(DEVICE).float()
                W = mod.weight.data.clone().to(DEVICE)
                b = mod.bias.data.clone().to(DEVICE) if getattr(mod, 'bias', None) is not None else None
                out_f, in_f = W.shape
                
                full_mod_name = f"{layer_name}.{name}"
                lr = resolve_dynamic_rank(full_mod_name, in_f, out_f, dynamic_ranks, args.ratio, args.seqlen)
                    
                print(f"Compressing {full_mod_name} | Dims: ({out_f}, {in_f}) | Low rank: {lr}")
                U, S, VT = torch.linalg.svd(W, full_matrices=False)
                s_sqrt = torch.diag(torch.sqrt(S))
                return SVDLinearLayer(
                    vt_parameter=torch.matmul(s_sqrt[:lr, :lr], VT[:lr, :]),
                    u_parameter=torch.matmul(U[:, :lr], s_sqrt[:lr, :lr]), bias=b
                ).to(DEVICE).train()

            svd_gate = create_svd_layer(mod_gate, name_gate)
            svd_up = create_svd_layer(mod_up, name_up)

            optimizer = torch.optim.AdamW(list(svd_gate.parameters()) + list(svd_up.parameters()), lr=5e-4, weight_decay=0.0, fused=True)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.gradient_epochs, eta_min=1e-6)
            loss_fn = FastHybridLoss(alpha=args.default_alpha, weights=None).to(DEVICE)
            
            # Rechunk along sequence dim for SwiGLU (tokens are independent in MLPs)
            cpu_inputs = rechunk_seqlen(cpu_inputs, mlp_chunk_seqlen)
            cpu_inputs_n = rechunk_seqlen(cpu_inputs_n, mlp_chunk_seqlen)
            cpu_t_fused = rechunk_seqlen(cpu_t_fused, mlp_chunk_seqlen)
            
            num_samples = cpu_inputs.size(0)
            pre_sliced = [{'inp_c': cpu_inputs[i:i+args.calib_eff_batch_size], 'inp_n': cpu_inputs_n[i:i+args.calib_eff_batch_size], 
                           't_fused': cpu_t_fused[i:i+args.calib_eff_batch_size]} 
                          for i in range(0, num_samples, args.calib_eff_batch_size)]
                          
            epoch_pbar = tqdm(range(args.gradient_epochs), desc=f"Optimizing Joint SwiGLU ({name_gate} & {name_up})", leave=False)
            for epoch in epoch_pbar:
                gamma_l = 1.0 - (epoch / max(1, args.gradient_epochs - 1))
                epoch_loss = 0
                for b_idx in torch.randperm(len(pre_sliced)).tolist():
                    b_data = pre_sliced[b_idx]
                    batch_act_c = b_data['inp_c'].to(DEVICE, non_blocking=True)
                    batch_act_n = b_data['inp_n'].to(DEVICE, non_blocking=True)
                    tgt_fused = b_data['t_fused'].to(DEVICE, non_blocking=True)
                    
                    optimizer.zero_grad(set_to_none=True)
                    loss_accum = 0
                    
                    global_target_scale = 0.0
                    global_mags_sum = 0.0
                    total_elements = 0
                    total_tokens = 0
                    with torch.no_grad():
                        for micro_start in range(0, batch_act.size(0), args.calib_batch_size):
                            tgt_fused_m = tgt_fused[micro_start:micro_start+args.calib_batch_size]
                            target_f32 = tgt_fused_m.float()
                            global_target_scale += (target_f32 ** 2).sum().item()
                            total_elements += target_f32.numel()
                            target_mags = torch.norm(target_f32, p=2, dim=-1)
                            global_mags_sum += target_mags.sum().item()
                            total_tokens += target_mags.numel()
                    global_target_scale = (global_target_scale / total_elements) + 1e-8
                    global_mags_mean = (global_mags_sum / total_tokens) + 1e-8
                    
                    for micro_start in range(0, batch_act.size(0), args.calib_batch_size):
                        act_c_m = batch_act_c[micro_start:micro_start+args.calib_batch_size]
                        act_n_m = batch_act_n[micro_start:micro_start+args.calib_batch_size]
                        act_m = (1.0 - gamma_l) * act_n_m + gamma_l * act_c_m
                        tgt_fused_m = tgt_fused[micro_start:micro_start+args.calib_batch_size]
                        
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            out_g = svd_gate(act_m)
                            out_u = svd_up(act_m)
                            output_mixed = activation_fn(out_g) * out_u
                            
                            out_g_c = svd_gate(act_c_m)
                            out_u_c = svd_up(act_c_m)
                            output_clean = activation_fn(out_g_c) * out_u_c
                            
                            with torch.no_grad():
                                target_f32 = tgt_fused_m.float()
                                target_mags = torch.norm(target_f32, p=2, dim=-1)
                                mag_weights = target_mags / global_mags_mean
                                target_scale = global_target_scale
                            
                            capacity_factor = svd_gate.u_parameter.size(1) / min(svd_gate.u_parameter.size(0), svd_gate.vt_parameter.size(1))
                            lambda_l = 1.0 * depth_factor * capacity_factor
                            
                            micro_loss_mixed = loss_fn(output_mixed.float(), target_f32, mag_weights, target_scale)
                            micro_loss_clean = loss_fn(output_clean.float(), target_f32, mag_weights, target_scale)
                            micro_loss = micro_loss_mixed + lambda_l * micro_loss_clean
                        
                        (micro_loss * (act_m.size(0) / batch_act.size(0))).backward()
                        loss_accum += micro_loss.item() * (act_m.size(0) / batch_act.size(0))
                    
                    torch.nn.utils.clip_grad_norm_(list(svd_gate.parameters()) + list(svd_up.parameters()), max_norm=5.0)
                    optimizer.step()
                    epoch_loss += loss_accum
                
                scheduler.step()
                epoch_pbar.set_postfix({'loss': f"{epoch_loss/len(pre_sliced):.4f}"})
            
            svd_gate.eval().bfloat16()
            svd_up.eval().bfloat16()
            replace_module_by_name(layer, name_gate, svd_gate)
            replace_module_by_name(layer, name_up, svd_up)
            
            del svd_gate, svd_up, mod_gate, mod_up, cpu_inputs, cpu_t_fused, pre_sliced, optimizer, loss_fn, scheduler
            if 'teacher_gate' in locals(): del teacher_gate
            if 'teacher_up' in locals(): del teacher_up
            if 'target_f32' in locals(): del target_f32
            if 'target_mags' in locals(): del target_mags
            if 'mag_weights' in locals(): del mag_weights
            if 'target_scale' in locals(): del target_scale
            if 'out_g' in locals(): del out_g
            if 'out_u' in locals(): del out_u
            if 'output' in locals(): del output
            gc.collect()
            try: ctypes.CDLL("libc.so.6").malloc_trim(0)
            except: pass
            torch.cuda.empty_cache()

    # ---------------------------------------------------------
    # POST-STEP: Compute pristine inputs for the NEXT layer
    # We do this using teacher_layer since layer has been altered
    # ---------------------------------------------------------
    next_clean_states = []
    next_noisy_states = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for i in range(len(clean_hidden_states)):
            batch_hidden_c = clean_hidden_states[i].to(DEVICE)
            batch_hidden_n = noisy_hidden_states[i].to(DEVICE)
            current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
            current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
            current_args = move_args_to_device(layer_args[i], DEVICE)
            
            layer_out_c = teacher_layer(batch_hidden_c, *current_args, **current_kwargs)[0]
            next_clean_states.append(layer_out_c.cpu().bfloat16())
            
            layer_out_n = layer(batch_hidden_n, *current_args, **current_kwargs)[0]
            next_noisy_states.append(layer_out_n.cpu().bfloat16())
            
            del batch_hidden_c, batch_hidden_n, current_kwargs, current_args, layer_out_c, layer_out_n

    clean_hidden_states = next_clean_states
    noisy_hidden_states = next_noisy_states

    del next_clean_states
    del teacher_layer
    layer.to('cpu')
    gc.collect()
    try: ctypes.CDLL("libc.so.6").malloc_trim(0)
    except: pass
    torch.cuda.empty_cache()

    # Per-layer RAM report to detect leaks early
    current_cpu_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
    print(f"[Layer {layer_idx}] done | Peak CPU RAM so far: {current_cpu_ram:.2f} GB")

del clean_hidden_states, layer_kwargs, layer_args
gc.collect()

torch.save({'model_state_dict': model.state_dict()}, save_path)

print("\n--- Layer-wise Calibration Complete ---")

# --- End Performance Tracking ---
end_time = time.perf_counter()
total_time = end_time - start_time
hours, remainder = divmod(total_time, 3600)
minutes, seconds = divmod(remainder, 60)

print("\n" + "="*40)
print("--- PERFORMANCE METRICS ---")
print(f"Total Execution Time : {int(hours)}h {int(minutes)}m {seconds:.2f}s")

if torch.cuda.is_available():
    # 'Allocated' is the size of the actual tensors.
    # 'Reserved' is the total VRAM PyTorch had to lock from the GPU. 
    # Reviewers care about Reserved because that determines if it fits on a 24GB card.
    peak_vram_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_vram_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
    
    print(f"Peak VRAM Allocated  : {peak_vram_allocated:.2f} GB")
    print(f"Peak VRAM Reserved   : {peak_vram_reserved:.2f} GB")

peak_cpu_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
print(f"Peak CPU RAM         : {peak_cpu_ram:.2f} GB")
print("="*40 + "\n")

final_params = sum(p.numel() for p in model.parameters())

print(f"\nModel size after compression (fp16): {final_params * 2 / (1024 ** 3):.2f} GB")
print(f"Compression ratio: {final_params / og_num_params:.2f}")