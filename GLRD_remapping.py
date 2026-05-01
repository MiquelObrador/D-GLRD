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
                   get_dobi_truncate, get_transformer_layers, move_kwargs_to_device, move_args_to_device, predict_rank, resolve_dynamic_rank)
from modules.modules import DobiSVDLinearLayer, FastHybridLoss, Catcher
from tqdm import tqdm
import os
import argparse
import gc
import time
import copy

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
parser.add_argument('--output-dir-base', type=str, default="results", help='Base directory to save results')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
parser.add_argument('--act-func', type=str, choices=['aware', 'unaware'], default='aware', help='Whether to apply activation function before computing local loss (aware) or not (unaware)')
parser.add_argument('--qk-alpha', type=float, default=0.25, help='Alpha weight for q_proj and k_proj losses')
parser.add_argument('--default-alpha', type=float, default=1.0, help='Alpha weight for default linear layers')
parser.add_argument('--loss-mse-type', type=str, choices=['plain', 'weighted'], default='plain', help='Whether base MSE loss uses channel importance weighting (`weighted`) or not (`plain`)')
parser.add_argument('--loss-cos-type', type=str, choices=['plain', 'weighted'], default='weighted', help='Whether Cosine similarity loss is volume weighted (`weighted`) or not (`plain`)')

rank_group = parser.add_mutually_exclusive_group()
rank_group.add_argument('--dynamic-ranks', type=str, default=None, help='Path to a JSON file containing dynamic exact low-ranks for each layer.')
rank_group.add_argument('--use-heuristic', action='store_true', help='Use heuristic rank prediction instead of constant rank')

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

# Ensure directories exist
os.makedirs(args.output_dir_base, exist_ok=True)

start_time = time.perf_counter()

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

print(f"Loading model: {args.model_name}...")
model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.bfloat16, device_map="cpu")
tokenizer = AutoTokenizer.from_pretrained(args.model_name)

# Ensure parameters don't require gradients to save VRAM natively
for p in model.parameters():
    p.requires_grad_(False)

og_num_params = sum(p.numel() for p in model.parameters())
print(f"Number of parameters before compression: {og_num_params}")

filename = f"glrd_remapping_{args.model_name.split('/')[-1]}_r{args.ratio}_g{args.gradient_epochs}_cb{args.calib_eff_batch_size}"
save_path = f"{args.output_dir_base}/{filename}.pt"

# Dynamically map activation function (Handles LLaMA's SwiGLU, ViT's GELU, OPT's ReLU seamlessly)
act_type = (
    getattr(model.config, "hidden_act", None)
    or getattr(model.config, "activation_function", None)
)
activation_fn = ACT2FN[act_type] if (act_type and act_type in ACT2FN) else nn.Identity()

# Use activation in calibration for MLP layers if --act-func is aware
use_post_act_calibration = (args.act_func == 'aware')

print(
    f"Activation: '{act_type}'  |  "
    f"act-func: {args.act_func}  |  "
    f"post-act calibration={'enabled' if use_post_act_calibration else 'disabled'}"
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

# --- FIX: Keep model on DEVICE for the quick catch phase ---
model.eval().to(DEVICE)

transformer_layers, layer_prefix = get_transformer_layers(model)

# Mount the catcher to the first layer
original_layer_0 = transformer_layers[0]
transformer_layers[0] = Catcher(original_layer_0, clean_hidden_states, layer_kwargs, layer_args)

# Push data through to catch the inputs
with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    for batch in tqdm(calib_data, desc="Catching architecture inputs"):
        input_ids = batch['input_ids'].to(DEVICE)
        attention_mask = batch['attention_mask'].to(DEVICE)
        try:
            # We must use the base model to trigger kwargs generation
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        except ValueError:
            pass # Caught successfully!
        
        del input_ids, attention_mask

# --- FIX: Restore the model architecture and free VRAM ---
transformer_layers[0] = original_layer_0
model.to('cpu')
torch.cuda.empty_cache()

# --- PRE-COMPUTE AND NORMALIZE HEURISTIC RANKS ---
if args.use_heuristic:
    print("Normalizing heuristic ranks globally to hit exact target ratio...")
    total_target_params = 0
    total_raw_heuristic_params = 0
    raw_ranks = {}
    
    total_layers = len(transformer_layers)
    for layer_idx, layer in enumerate(transformer_layers):
        layer_name = f"{layer_prefix}.{layer_idx}"
        for sub_name, module in layer.named_modules():
            if isinstance(module, nn.Linear):
                full_name = f"{layer_name}.{sub_name}"
                in_f, out_f = module.in_features, module.out_features
                
                target_params = (in_f * out_f * args.ratio)
                total_target_params += target_params
                
                base_rank = get_dobi_truncate(in_f, out_f, args.ratio)
                proj_type = sub_name.split('.')[-1]
                raw_rank = predict_rank(layer_idx, proj_type, base_rank, total_layers)
                
                raw_ranks[full_name] = {'rank': raw_rank, 'in_f': in_f, 'out_f': out_f}
                total_raw_heuristic_params += raw_rank * (in_f + out_f)
    
    normalization_factor = total_target_params / total_raw_heuristic_params if total_raw_heuristic_params > 0 else 1.0
    
    normalized_heuristic_ranks = {}
    for full_name, info in raw_ranks.items():
        adjusted_rank = max(1, int(round(info['rank'] * normalization_factor)))
        adjusted_rank = min(adjusted_rank, min(info['in_f'], info['out_f']))
        normalized_heuristic_ranks[full_name] = adjusted_rank
    
    print(f"Heuristic normalization factor: {normalization_factor:.4f}")

# 2. Iterate layer by layer
for layer_idx, layer in enumerate(tqdm(transformer_layers, desc="Processing Transformer layers")):
    layer_name = f"{layer_prefix}.{layer_idx}"
    
    linear_names_in_layer = []
    for sub_name, module in layer.named_modules():
        if isinstance(module, nn.Linear):
            linear_names_in_layer.append(f"{layer_name}.{sub_name}")

    layer.to(DEVICE).eval()

    # FIX: Create a pristine teacher copy to prevent target corruption.
    teacher_layer = copy.deepcopy(layer).to(DEVICE).eval()
    
    # Find all linear layers strictly relative to this layer (e.g., "self_attn.q_proj")
    linear_sub_names = [name for name, module in layer.named_modules() if isinstance(module, nn.Linear)]

    # ---------------------------------------------------------
    # PRE-STEP: Compute pristine inputs for the NEXT layer
    # We do this BEFORE altering any layers in the current layer!
    # ---------------------------------------------------------
    next_clean_states = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for i in range(len(clean_hidden_states)):
            batch_hidden = clean_hidden_states[i].to(DEVICE)
            current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
            current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
            current_args = move_args_to_device(layer_args[i], DEVICE)
            layer_out = layer(batch_hidden, *current_args, **current_kwargs)[0] 
            next_clean_states.append(layer_out.cpu().bfloat16())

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

        grouped_linears.append([name])
        processed_linears.add(name)

    for group in grouped_linears:
        if len(group) == 1:
            relative_name = group[0]
            full_name = f"{layer_name}.{relative_name}"
            module = layer.get_submodule(relative_name)

            # 1. On-The-Fly Activation & Target Gathering
            layer_activations = []
            layer_targets = [] 
            compute_importance = (args.loss_mse_type == 'weighted')
            running_importance = torch.zeros(module.out_features, dtype=torch.float32) if compute_importance else None
            
            def get_input_hook():
                def hook(mod, inp, out):
                    inp_tensor = inp[0].detach().cpu()
                    if inp_tensor.dim() == 2:
                        inp_tensor = inp_tensor.reshape(1, args.seqlen, -1)
                    layer_activations.append(inp_tensor.bfloat16())
                return hook

            def get_output_hook():
                def hook(mod, inp, out):
                    out_tensor = out.detach().cpu()
                    if out_tensor.dim() == 2: 
                        out_tensor = out_tensor.reshape(1, args.seqlen, -1)
                    layer_targets.append(out_tensor.bfloat16()) 
                    if compute_importance:
                        running_importance.add_(out_tensor.abs().mean(dim=(0, 1)).float())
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
            
            if getattr(args, 'use_heuristic', False):
                low_rank = normalized_heuristic_ranks[full_name]
            else:
                low_rank = resolve_dynamic_rank(full_name, in_features, out_features, dynamic_ranks, args.ratio, args.seqlen, fallback_type='dobi')
                
            print(f"Compressing {layer_name}.{relative_name} | Dims: ({out_features}, {in_features}) | Low rank: {low_rank}")
            
            U, S, VT = torch.linalg.svd(W, full_matrices=False)
            usigma = U[:, :low_rank] * S[:low_rank].unsqueeze(0)
            vt_param = VT[:low_rank, :]
            svd_layer = DobiSVDLinearLayer(
                vt_parameter=vt_param,
                u_parameter=usigma,
                bias=b,
            ).to(DEVICE).train()

            is_gate_layer = "mlp.gate_proj" in relative_name or "fc1" in relative_name or "dense_h_to_4h" in relative_name or "fc_in" in relative_name
            activation = activation_fn if (is_gate_layer and use_post_act_calibration) else nn.Identity()

            optimizer = torch.optim.AdamW(svd_layer.parameters(), lr=5e-4, weight_decay=0.0, fused=True)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.gradient_epochs, eta_min=1e-6)
            
            if "q_proj" in relative_name or "k_proj" in relative_name: 
                current_alpha = args.qk_alpha
            else: 
                current_alpha = args.default_alpha

            current_mse_weights = imp_weights if args.loss_mse_type == 'weighted' else None    
            loss_fn = FastHybridLoss(alpha=current_alpha, weights=current_mse_weights).to(DEVICE)
            
            cpu_inputs = torch.cat(layer_activations, dim=0)
            cpu_targets = torch.cat(layer_targets, dim=0)
            del layer_activations, layer_targets
            
            num_samples = cpu_inputs.size(0)
            pre_sliced_batches = [{'inp': cpu_inputs[i:i+args.calib_eff_batch_size], 'tgt': cpu_targets[i:i+args.calib_eff_batch_size]} 
                                  for i in range(0, num_samples, args.calib_eff_batch_size)]
            
            epoch_pbar = tqdm(range(args.gradient_epochs), desc=f"Optimizing {relative_name}", leave=False)
            for epoch in epoch_pbar:
                epoch_loss = 0
                for b_idx in torch.randperm(len(pre_sliced_batches)).tolist():
                    b_data = pre_sliced_batches[b_idx]
                    batch_act = b_data['inp'].to(DEVICE, non_blocking=True)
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
                        act_m = batch_act[micro_start:micro_start+args.calib_batch_size]
                        tgt_m = batch_tgt[micro_start:micro_start+args.calib_batch_size]
                        
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            output = activation(svd_layer(act_m))
                            with torch.no_grad():
                                target = activation(tgt_m)
                                target_f32 = target.float()
                                target_mags = torch.norm(target_f32, p=2, dim=-1)
                                if args.loss_cos_type == 'weighted':
                                    mag_weights = target_mags / global_mags_mean
                                else:
                                    mag_weights = torch.ones_like(target_mags)
                            micro_loss = loss_fn(output.float(), target_f32, mag_weights, global_target_scale)
                            
                        (micro_loss * (act_m.size(0) / batch_act.size(0))).backward()
                        loss_accum += micro_loss.item() * (act_m.size(0) / batch_act.size(0))
                        
                    torch.nn.utils.clip_grad_norm_(svd_layer.parameters(), max_norm=5.0)
                    optimizer.step()
                    epoch_loss += loss_accum
                scheduler.step()
                epoch_pbar.set_postfix({'loss': f"{epoch_loss/len(pre_sliced_batches):.4f}"})
            
            svd_layer.pack()
            svd_layer.eval().bfloat16()
            replace_module_by_name(layer, relative_name, svd_layer)
            
            del svd_layer, module, W, U, S, VT, cpu_inputs, cpu_targets, pre_sliced_batches, imp_weights, optimizer, loss_fn, scheduler
            gc.collect()
            torch.cuda.empty_cache()

        elif len(group) == 3 and "q_proj" in group[0] and "k_proj" in group[1] and "v_proj" in group[2]:
            # Joint optimization for Q, K, and V
            name_q, name_k, name_v = group[0], group[1], group[2]
            full_q, full_k, full_v = f"{layer_name}.{name_q}", f"{layer_name}.{name_k}", f"{layer_name}.{name_v}"
            mod_q = layer.get_submodule(name_q)
            mod_k = layer.get_submodule(name_k)
            mod_v = layer.get_submodule(name_v)

            layer_activations = []
            targets_q = []
            targets_k = []
            targets_v = []
            
            def get_input_hook():
                def hook(mod, inp, out):
                    inp_tensor = inp[0].detach().cpu()
                    if inp_tensor.dim() == 2:
                        inp_tensor = inp_tensor.reshape(1, args.seqlen, -1)
                    layer_activations.append(inp_tensor.bfloat16())
                return hook

            def get_output_hook_q():
                def hook(mod, inp, out):
                    out_tensor = out.detach().cpu()
                    if out_tensor.dim() == 2: 
                        out_tensor = out_tensor.reshape(1, args.seqlen, -1)
                    targets_q.append(out_tensor.bfloat16())
                return hook

            def get_output_hook_k():
                def hook(mod, inp, out):
                    out_tensor = out.detach().cpu()
                    if out_tensor.dim() == 2: 
                        out_tensor = out_tensor.reshape(1, args.seqlen, -1)
                    targets_k.append(out_tensor.bfloat16())
                return hook

            def get_output_hook_v():
                def hook(mod, inp, out):
                    out_tensor = out.detach().cpu()
                    if out_tensor.dim() == 2: 
                        out_tensor = out_tensor.reshape(1, args.seqlen, -1)
                    targets_v.append(out_tensor.bfloat16())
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

            def create_svd_layer(mod, name, full_name):
                mod.to(DEVICE).float()
                W = mod.weight.data.clone().to(DEVICE)
                b = mod.bias.data.clone().to(DEVICE) if getattr(mod, 'bias', None) is not None else None
                out_f, in_f = W.shape
                
                if getattr(args, 'use_heuristic', False):
                    lr = normalized_heuristic_ranks[full_name]
                else:
                    lr = resolve_dynamic_rank(full_name, in_f, out_f, dynamic_ranks, args.ratio, args.seqlen, fallback_type='dobi')
                    
                print(f"Compressing {full_name} | Dims: ({out_f}, {in_f}) | Low rank: {lr}")
                U, S, VT = torch.linalg.svd(W, full_matrices=False)
                usigma = U[:, :lr] * S[:lr].unsqueeze(0)
                vt_param = VT[:lr, :]
                return DobiSVDLinearLayer(
                    vt_parameter=vt_param,
                    u_parameter=usigma, bias=b
                ).to(DEVICE).train()

            svd_q = create_svd_layer(mod_q, name_q, full_q)
            svd_k = create_svd_layer(mod_k, name_k, full_k)
            svd_v = create_svd_layer(mod_v, name_v, full_v)

            optimizer = torch.optim.AdamW(list(svd_q.parameters()) + list(svd_k.parameters()) + list(svd_v.parameters()), lr=5e-4, weight_decay=0.0, fused=True)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.gradient_epochs, eta_min=1e-6)
            
            # Using KLDivLoss to match probabilities
            criterion = nn.KLDivLoss(reduction='batchmean', log_target=True).to(DEVICE)

            current_alpha = args.qk_alpha
            current_mse_weights = None

            loss_fn = FastHybridLoss(alpha=current_alpha, weights=current_mse_weights).to(DEVICE)
            
            cpu_inputs = torch.cat(layer_activations, dim=0)
            cpu_t_q = torch.cat(targets_q, dim=0)
            cpu_t_k = torch.cat(targets_k, dim=0)
            cpu_t_v = torch.cat(targets_v, dim=0)
            del layer_activations, targets_q, targets_k, targets_v
            num_samples = cpu_inputs.size(0)

            pre_sliced = [{'inp': cpu_inputs[i:i+args.calib_eff_batch_size], 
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
            else:
                # fallback: recompute from position_ids
                position_ids = layer_kwargs[0]['position_ids'].to(DEVICE)
                dummy = torch.zeros(1, args.seqlen, mod_q.out_features, device=DEVICE)
                cos, sin = layer.self_attn.rotary_emb(dummy, position_ids)

            def compute_logits(q_states, k_states, cos, sin, num_h, num_kv_h, h_dim, bsz, seqlen):
                q_states = q_states.view(bsz, seqlen, num_h, h_dim).transpose(1, 2)
                k_states = k_states.view(bsz, seqlen, num_kv_h, h_dim).transpose(1, 2)
                
                # Apply RoPE before the matmul — this is the fix
                q_states, k_states = apply_rotary_pos_emb(q_states, k_states, cos, sin)
                
                if num_kv_h != num_h:
                    k_states = k_states.repeat_interleave(num_h // num_kv_h, dim=1)
                
                logits = torch.matmul(q_states, k_states.transpose(2, 3)) / math.sqrt(h_dim)
                causal_mask = torch.triu(torch.ones(seqlen, seqlen, device=logits.device), diagonal=1).bool()
                logits = logits.masked_fill(causal_mask, -1e9)
                return logits

            epoch_pbar = tqdm(range(args.gradient_epochs), desc=f"Optimizing Q,K,V ({name_q}, {name_k}, {name_v})", leave=False)
            for epoch in epoch_pbar:
                epoch_loss = 0
                for b_idx in torch.randperm(len(pre_sliced)).tolist():
                    b_data = pre_sliced[b_idx]
                    batch_act = b_data['inp'].to(DEVICE, non_blocking=True)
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
                            teacher_logits = compute_logits(tgt_q_m, tgt_k_m, cos, sin, num_heads, num_kv_heads, head_dim, tgt_q_m.size(0), args.seqlen)
                            teacher_probs = F.softmax(teacher_logits, dim=-1)
                            tgt_v_states = tgt_v_m.view(tgt_q_m.size(0), args.seqlen, num_kv_heads, head_dim).transpose(1, 2)
                            if num_kv_heads != num_heads:
                                tgt_v_states = tgt_v_states.repeat_interleave(num_heads // num_kv_heads, dim=1)
                            target_m = torch.matmul(teacher_probs, tgt_v_states)
                            target_f32 = target_m.float()
                            
                            global_target_scale += (target_f32 ** 2).sum().item()
                            total_elements += target_f32.numel()
                            target_mags = torch.norm(target_f32, p=2, dim=-1)
                            global_mags_sum += target_mags.sum().item()
                            total_tokens += target_mags.numel()
                    global_target_scale = (global_target_scale / total_elements) + 1e-8
                    global_mags_mean = (global_mags_sum / total_tokens) + 1e-8
                    
                    for micro_start in range(0, batch_act.size(0), args.calib_batch_size):
                        act_m = batch_act[micro_start:micro_start+args.calib_batch_size]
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
                                teacher_logits = compute_logits(tgt_q_f, tgt_k_f, cos, sin, num_heads, num_kv_heads, head_dim, act_m.size(0), args.seqlen)
                                teacher_probs = F.softmax(teacher_logits, dim=-1)
                                tgt_v_states = tgt_v_f.view(act_m.size(0), args.seqlen, num_kv_heads, head_dim).transpose(1, 2)
                                if num_kv_heads != num_heads:
                                    tgt_v_states = tgt_v_states.repeat_interleave(num_heads // num_kv_heads, dim=1)

                                target = torch.matmul(teacher_probs, tgt_v_states)

                                target_f32 = target.float()
                                target_mags = torch.norm(target_f32, p=2, dim=-1)
                                if args.loss_cos_type == 'weighted':
                                    mag_weights = target_mags / global_mags_mean
                                else:
                                    mag_weights = torch.ones_like(target_mags)
                                target_scale = global_target_scale

                            student_logits = compute_logits(out_q, out_k, cos, sin, num_heads, num_kv_heads, head_dim, act_m.size(0), args.seqlen)    
                            student_probs = F.softmax(student_logits, dim=-1)
                            # process V
                            out_v_states = out_v.view(act_m.size(0), args.seqlen, num_kv_heads, head_dim).transpose(1, 2)
                            
                            if num_kv_heads != num_heads:
                                out_v_states = out_v_states.repeat_interleave(num_heads // num_kv_heads, dim=1)
                            
                            # calculate attention output
                            student_attn_out = torch.matmul(student_probs, out_v_states)

                            micro_loss = loss_fn(student_attn_out.float(), target_f32, mag_weights, target_scale) + criterion(F.log_softmax(student_logits, dim=-1), F.log_softmax(teacher_logits, dim=-1))
                        
                        (micro_loss * (act_m.size(0) / batch_act.size(0))).backward()
                        loss_accum += micro_loss.item() * (act_m.size(0) / batch_act.size(0))
                    
                    torch.nn.utils.clip_grad_norm_(list(svd_q.parameters()) + list(svd_k.parameters()) + list(svd_v.parameters()), max_norm=5.0)
                    optimizer.step()
                    epoch_loss += loss_accum
                
                scheduler.step()
                epoch_pbar.set_postfix({'loss': f"{epoch_loss/len(pre_sliced):.4f}"})
            
            svd_q.pack()
            svd_q.eval().bfloat16()
            svd_k.pack()
            svd_k.eval().bfloat16()
            svd_v.pack()
            svd_v.eval().bfloat16()
            replace_module_by_name(layer, name_q, svd_q)
            replace_module_by_name(layer, name_k, svd_k)
            replace_module_by_name(layer, name_v, svd_v)
            
            del svd_q, svd_k, svd_v, mod_q, mod_k, mod_v, cpu_inputs, cpu_t_q, cpu_t_k, cpu_t_v, pre_sliced, optimizer, loss_fn, scheduler, criterion
            del teacher_q, teacher_k, teacher_v, teacher_logits, student_logits, teacher_probs, student_probs, target, tgt_v_states, out_v_states, target_f32, target_mags, mag_weights, target_scale
            gc.collect()
            torch.cuda.empty_cache()

        else:
            # Joint optimization for SwiGLU (gate_proj and up_proj)
            name_gate, name_up = group[0], group[1]
            full_gate, full_up = f"{layer_name}.{name_gate}", f"{layer_name}.{name_up}"
            mod_gate = layer.get_submodule(name_gate)
            mod_up = layer.get_submodule(name_up)
            
            layer_activations = []
            targets_gate, targets_up = [], []
            
            def get_input_hook():
                def hook(mod, inp, out):
                    inp_tensor = inp[0].detach().cpu()
                    if inp_tensor.dim() == 2:
                        inp_tensor = inp_tensor.reshape(1, args.seqlen, -1)
                    layer_activations.append(inp_tensor.bfloat16())
                return hook

            def get_output_hook(target_list):
                def hook(mod, inp, out):
                    out_tensor = out.detach().cpu()
                    if out_tensor.dim() == 2: 
                        out_tensor = out_tensor.reshape(1, args.seqlen, -1)
                    target_list.append(out_tensor.bfloat16()) 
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

            # Get Teacher Targets
            teacher_gate = teacher_layer.get_submodule(name_gate)
            teacher_up = teacher_layer.get_submodule(name_up)
            h_gate = teacher_gate.register_forward_hook(get_output_hook(targets_gate))
            h_up = teacher_up.register_forward_hook(get_output_hook(targets_up))
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    batch_hidden = clean_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_kwargs = add_rope_to_kwargs(layer, current_kwargs, DEVICE, args.seqlen)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = teacher_layer(batch_hidden, *current_args, **current_kwargs) 
            h_gate.remove()
            h_up.remove()

            def create_svd_layer(mod, name, full_name):
                mod.to(DEVICE).float()
                W = mod.weight.data.clone().to(DEVICE)
                b = mod.bias.data.clone().to(DEVICE) if getattr(mod, 'bias', None) is not None else None
                out_f, in_f = W.shape
                
                if getattr(args, 'use_heuristic', False):
                    lr = normalized_heuristic_ranks[full_name]
                else:
                    lr = resolve_dynamic_rank(full_name, in_f, out_f, dynamic_ranks, args.ratio, args.seqlen, fallback_type='dobi')
                    
                print(f"Compressing {layer_name}.{name} | Dims: ({out_f}, {in_f}) | Low rank: {lr}")
                U, S, VT = torch.linalg.svd(W, full_matrices=False)
                usigma = U[:, :lr] * S[:lr].unsqueeze(0)
                vt_param = VT[:lr, :]
                return DobiSVDLinearLayer(
                    vt_parameter=vt_param,
                    u_parameter=usigma, bias=b
                ).to(DEVICE).train()

            svd_gate = create_svd_layer(mod_gate, name_gate, full_gate)
            svd_up = create_svd_layer(mod_up, name_up, full_up)

            optimizer = torch.optim.AdamW(list(svd_gate.parameters()) + list(svd_up.parameters()), lr=5e-4, weight_decay=0.0, fused=True)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.gradient_epochs, eta_min=1e-6)
            loss_fn = FastHybridLoss(alpha=args.default_alpha, weights=None).to(DEVICE)
            
            cpu_inputs = torch.cat(layer_activations, dim=0)
            cpu_t_gate = torch.cat(targets_gate, dim=0)
            cpu_t_up = torch.cat(targets_up, dim=0)
            del layer_activations, targets_gate, targets_up
            
            num_samples = cpu_inputs.size(0)
            pre_sliced = [{'inp': cpu_inputs[i:i+args.calib_eff_batch_size], 
                           't_g': cpu_t_gate[i:i+args.calib_eff_batch_size],
                           't_u': cpu_t_up[i:i+args.calib_eff_batch_size]} 
                          for i in range(0, num_samples, args.calib_eff_batch_size)]
                          
            epoch_pbar = tqdm(range(args.gradient_epochs), desc=f"Optimizing Joint SwiGLU ({name_gate} & {name_up})", leave=False)
            for epoch in epoch_pbar:
                epoch_loss = 0
                for b_idx in torch.randperm(len(pre_sliced)).tolist():
                    b_data = pre_sliced[b_idx]
                    batch_act = b_data['inp'].to(DEVICE, non_blocking=True)
                    tgt_g = b_data['t_g'].to(DEVICE, non_blocking=True)
                    tgt_u = b_data['t_u'].to(DEVICE, non_blocking=True)
                    
                    optimizer.zero_grad(set_to_none=True)
                    loss_accum = 0
                    
                    global_target_scale = 0.0
                    global_mags_sum = 0.0
                    total_elements = 0
                    total_tokens = 0
                    with torch.no_grad():
                        for micro_start in range(0, batch_act.size(0), args.calib_batch_size):
                            tgt_g_m = tgt_g[micro_start:micro_start+args.calib_batch_size]
                            tgt_u_m = tgt_u[micro_start:micro_start+args.calib_batch_size]
                            target_m = activation_fn(tgt_g_m) * tgt_u_m
                            target_f32 = target_m.float()
                            
                            global_target_scale += (target_f32 ** 2).sum().item()
                            total_elements += target_f32.numel()
                            target_mags = torch.norm(target_f32, p=2, dim=-1)
                            global_mags_sum += target_mags.sum().item()
                            total_tokens += target_mags.numel()
                    global_target_scale = (global_target_scale / total_elements) + 1e-8
                    global_mags_mean = (global_mags_sum / total_tokens) + 1e-8
                    
                    for micro_start in range(0, batch_act.size(0), args.calib_batch_size):
                        act_m = batch_act[micro_start:micro_start+args.calib_batch_size]
                        tgt_g_m = tgt_g[micro_start:micro_start+args.calib_batch_size]
                        tgt_u_m = tgt_u[micro_start:micro_start+args.calib_batch_size]
                        
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            out_g = svd_gate(act_m)
                            out_u = svd_up(act_m)
                            # SwiGLU activation applied to joint element-wise product
                            output = activation_fn(out_g) * out_u
                            
                            with torch.no_grad():
                                target = activation_fn(tgt_g_m) * tgt_u_m
                                target_f32 = target.float()
                                target_mags = torch.norm(target_f32, p=2, dim=-1)
                                mag_weights = target_mags / global_mags_mean
                                target_scale = global_target_scale
                            
                            micro_loss = loss_fn(output.float(), target_f32, mag_weights, target_scale)
                        
                        (micro_loss * (act_m.size(0) / batch_act.size(0))).backward()
                        loss_accum += micro_loss.item() * (act_m.size(0) / batch_act.size(0))
                    
                    torch.nn.utils.clip_grad_norm_(list(svd_gate.parameters()) + list(svd_up.parameters()), max_norm=5.0)
                    optimizer.step()
                    epoch_loss += loss_accum
                
                scheduler.step()
                epoch_pbar.set_postfix({'loss': f"{epoch_loss/len(pre_sliced):.4f}"})
            
            svd_gate.pack()
            svd_up.pack()
            svd_gate.eval().bfloat16()
            svd_up.eval().bfloat16()
            replace_module_by_name(layer, name_gate, svd_gate)
            replace_module_by_name(layer, name_up, svd_up)
            
            del svd_gate, svd_up, mod_gate, mod_up, cpu_inputs, cpu_t_gate, cpu_t_up, pre_sliced, optimizer, loss_fn, scheduler
            gc.collect()
            torch.cuda.empty_cache()

    clean_hidden_states = next_clean_states
    
    del next_clean_states
    del teacher_layer
    layer.to('cpu')
    gc.collect()
    torch.cuda.empty_cache()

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
print("="*40 + "\n")

final_params = sum(p.numel() for p in model.parameters())

print(f"\nModel size after compression (fp16): {final_params * 2 / (1024 ** 3):.2f} GB")
print(f"Compression ratio: {final_params / og_num_params:.2f}")