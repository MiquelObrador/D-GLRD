import sys
import os

# Add parent directory to path so imports work when running as script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.activations import ACT2FN
from utils.utils import (replace_module_by_name, get_calib_train_data,
                   get_truncate)
from modules.modules import SVDLinearLayer, FastHybridLoss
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
parser.add_argument('--calib-batch-size', type=int, default=8, help='Batch size for calibration gradient descent')
parser.add_argument('--gradient-epochs', type=int, default=50, help='Number of epochs for calibration')
parser.add_argument('--batch-size', type=int, default=1, help='Batch size for global data gathering')
parser.add_argument('--output-dir-base', type=str, default="results", help='Base directory to save results')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
parser.add_argument('--act-func', type=str, choices=['aware', 'unaware'], default='aware', help='Whether to apply activation function before computing local loss (aware) or not (unaware)')
parser.add_argument('--qk-alpha', type=float, default=0.25, help='Alpha weight for q_proj and k_proj losses')
parser.add_argument('--default-alpha', type=float, default=1.0, help='Alpha weight for default linear layers')
parser.add_argument('--loss-mse-type', type=str, choices=['plain', 'weighted'], default='plain', help='Whether base MSE loss uses channel importance weighting (`weighted`) or not (`plain`)')
parser.add_argument('--loss-cos-type', type=str, choices=['plain', 'weighted'], default='weighted', help='Whether Cosine similarity loss is volume weighted (`weighted`) or not (`plain`)')

args = parser.parse_args()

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
model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(args.model_name)

# Ensure parameters don't require gradients to save VRAM natively
for p in model.parameters():
    p.requires_grad_(False)

og_num_params = sum(p.numel() for p in model.parameters())
print(f"Number of parameters before compression: {og_num_params}")

filename = f"glrd_{args.model_name.split('/')[-1]}_r{args.ratio}_g{args.gradient_epochs}_cb{args.calib_batch_size}"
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

class Catcher(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.caught_args = None

    def forward(self, *args, **kwargs):
        # args[0] is always the hidden_states tensor
        clean_hidden_states.append(args[0].detach().cpu().bfloat16())
        # FIX: preserve any positional args after hidden_states
        self.caught_args = args[1:]
        
        # Catch the kwargs (attention_mask, position_embeddings, etc.) and move to CPU
        cpu_kwargs = {}
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor): 
                cpu_kwargs[k] = v.detach().cpu()
            elif isinstance(v, tuple): 
                cpu_kwargs[k] = tuple(t.detach().cpu() if isinstance(t, torch.Tensor) else t for t in v)
            else: 
                cpu_kwargs[k] = v
                
        layer_kwargs.append(cpu_kwargs)
        # FIX: capture positional args on CPU alongside kwargs
        cpu_args = []
        for v in self.caught_args:
            if isinstance(v, torch.Tensor):
                cpu_args.append(v.detach().cpu())
            elif isinstance(v, tuple):
                cpu_args.append(tuple(t.detach().cpu() if isinstance(t, torch.Tensor) else t for t in v))
            else:
                cpu_args.append(v)
        layer_args.append(tuple(cpu_args))
        raise ValueError("Catch Complete") # Abort the forward pass early!

# --- FIX: Keep model on DEVICE for the quick catch phase ---
model.eval().to(DEVICE)

# FIX: Robustly extract transformer layers for different model families.
def get_transformer_layers(m):
    if hasattr(m, "model") and hasattr(m.model, "layers"):
        return m.model.layers, "model.layers"
    if hasattr(m, "model") and hasattr(m.model, "decoder") and hasattr(m.model.decoder, "layers"):
        return m.model.decoder.layers, "model.decoder.layers"
    if hasattr(m, "encoder") and hasattr(m.encoder, "layer"):
        return m.encoder.layer, "encoder.layer"
    if hasattr(m, "gpt_neox") and hasattr(m.gpt_neox, "layers"):
        return m.gpt_neox.layers, "gpt_neox.layers"
    raise AttributeError("Unable to locate transformer layer list on this model.")

transformer_layers, layer_prefix = get_transformer_layers(model)

# Mount the catcher to the first layer
original_layer_0 = transformer_layers[0]
transformer_layers[0] = Catcher(original_layer_0)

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

# Helper to move kwargs back to GPU during the layer loop
def move_kwargs_to_device(kwargs, device):
    new_kwargs = {}
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor):
            new_kwargs[k] = v.to(device)
        elif isinstance(v, tuple):
            new_kwargs[k] = tuple(t.to(device) if isinstance(t, torch.Tensor) else t for t in v)
        else:
            new_kwargs[k] = v
    return new_kwargs

# Helper to move args back to GPU during the layer loop
def move_args_to_device(args_list, device):
    new_args = []
    for v in args_list:
        if isinstance(v, torch.Tensor):
            new_args.append(v.to(device))
        elif isinstance(v, tuple):
            new_args.append(tuple(t.to(device) if isinstance(t, torch.Tensor) else t for t in v))
        else:
            new_args.append(v)
    return tuple(new_args)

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
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = layer(batch_hidden, *current_args, **current_kwargs) 
            hook_handle.remove()

            teacher_module = teacher_layer.get_submodule(relative_name)
            hook_handle = teacher_module.register_forward_hook(get_output_hook())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    batch_hidden = clean_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = teacher_layer(batch_hidden, *current_args, **current_kwargs) 
            hook_handle.remove()
            
            imp_weights = (running_importance / len(clean_hidden_states))
            imp_weights = torch.clamp(imp_weights / imp_weights.max(), min=0.01).to(DEVICE)
            
            del running_importance
            
            module.to(DEVICE).float()
            W = module.weight.data.clone().to(DEVICE)
            b = module.bias.data.clone().to(DEVICE) if getattr(module, 'bias', None) is not None else None
            
            out_features, in_features = W.shape
            low_rank = get_truncate(in_features, out_features, args.ratio)
            U, S, VT = torch.linalg.svd(W, full_matrices=False)
            s_sqrt = torch.diag(torch.sqrt(S))
            svd_layer = SVDLinearLayer(
                vt_parameter=torch.matmul(s_sqrt[:low_rank, :low_rank], VT[:low_rank, :]),
                u_parameter=torch.matmul(U[:, :low_rank], s_sqrt[:low_rank, :low_rank]),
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
            
            cpu_inputs = torch.cat(layer_activations, dim=0).pin_memory()
            cpu_targets = torch.cat(layer_targets, dim=0).pin_memory()
            del layer_activations, layer_targets
            
            num_samples = cpu_inputs.size(0)
            pre_sliced_batches = [{'inp': cpu_inputs[i:i+args.calib_batch_size], 'tgt': cpu_targets[i:i+args.calib_batch_size]} 
                                  for i in range(0, num_samples, args.calib_batch_size)]
            
            epoch_pbar = tqdm(range(args.gradient_epochs), desc=f"Optimizing {relative_name}", leave=False)
            for epoch in epoch_pbar:
                epoch_loss = 0
                for b_idx in torch.randperm(len(pre_sliced_batches)).tolist():
                    b_data = pre_sliced_batches[b_idx]
                    batch_act = b_data['inp'].to(DEVICE, non_blocking=True)
                    batch_tgt = b_data['tgt'].to(DEVICE, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True) 
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        output = activation(svd_layer(batch_act))
                        with torch.no_grad():
                            target = activation(batch_tgt)
                            target_f32 = target.float()
                            target_mags = torch.norm(target_f32, p=2, dim=-1)
                            if args.loss_cos_type == 'weighted':
                                mag_weights = target_mags / (target_mags.mean() + 1e-8)
                            else:
                                mag_weights = torch.ones_like(target_mags)
                            target_scale = (target_f32 ** 2).mean() + 1e-8
                        loss = loss_fn(output.float(), target_f32, mag_weights, target_scale)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(svd_layer.parameters(), max_norm=5.0)
                    optimizer.step()
                    epoch_loss += loss.item()
                scheduler.step()
                epoch_pbar.set_postfix({'loss': f"{epoch_loss/len(pre_sliced_batches):.4f}"})
            
            svd_layer.eval().bfloat16()
            replace_module_by_name(layer, relative_name, svd_layer)
            
            del svd_layer, module, W, U, S, VT, cpu_inputs, cpu_targets, pre_sliced_batches, imp_weights, optimizer, loss_fn, scheduler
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

            def get_output_hook():
                def hook(mod, inp, out):
                    out_tensor = out.detach().cpu()
                    if out_tensor.dim() == 2: 
                        out_tensor = out_tensor.reshape(1, args.seqlen, -1)
                    layer_targets.append(out_tensor.bfloat16()) 
                    if compute_importance:
                        running_importance.add_(out_tensor.abs().mean(dim=(0, 1)).float())
                return hook

            # Get inputs
            hook_handle = mod_gate.register_forward_hook(get_input_hook())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    batch_hidden = clean_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = layer(batch_hidden, *current_args, **current_kwargs) 
            hook_handle.remove()

            # Get Teacher Targets
            teacher_gate = teacher_layer.get_submodule(name_gate)
            teacher_up = teacher_layer.get_submodule(name_up)
            h_gate = teacher_gate.register_forward_hook(get_output_hook())
            h_up = teacher_up.register_forward_hook(get_output_hook())
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(len(clean_hidden_states)):
                    batch_hidden = clean_hidden_states[i].to(DEVICE)
                    current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                    current_args = move_args_to_device(layer_args[i], DEVICE)
                    _ = teacher_layer(batch_hidden, *current_args, **current_kwargs) 
            h_gate.remove()
            h_up.remove()

            def create_svd_layer(mod):
                mod.to(DEVICE).float()
                W = mod.weight.data.clone().to(DEVICE)
                b = mod.bias.data.clone().to(DEVICE) if getattr(mod, 'bias', None) is not None else None
                out_f, in_f = W.shape
                lr = get_truncate(in_f, out_f, args.ratio)
                U, S, VT = torch.linalg.svd(W, full_matrices=False)
                s_sqrt = torch.diag(torch.sqrt(S))
                return SVDLinearLayer(
                    vt_parameter=torch.matmul(s_sqrt[:lr, :lr], VT[:lr, :]),
                    u_parameter=torch.matmul(U[:, :lr], s_sqrt[:lr, :lr]), bias=b
                ).to(DEVICE).train()

            svd_gate = create_svd_layer(mod_gate)
            svd_up = create_svd_layer(mod_up)

            optimizer = torch.optim.AdamW(list(svd_gate.parameters()) + list(svd_up.parameters()), lr=5e-4, weight_decay=0.0, fused=True)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.gradient_epochs, eta_min=1e-6)
            loss_fn = FastHybridLoss(alpha=args.default_alpha, weights=None).to(DEVICE)
            
            cpu_inputs = torch.cat(layer_activations, dim=0).pin_memory()
            cpu_t_gate = torch.cat(targets_gate, dim=0).pin_memory()
            cpu_t_up = torch.cat(targets_up, dim=0).pin_memory()
            del layer_activations, targets_gate, targets_up
            
            num_samples = cpu_inputs.size(0)
            pre_sliced = [{'inp': cpu_inputs[i:i+args.calib_batch_size], 
                           't_g': cpu_t_gate[i:i+args.calib_batch_size],
                           't_u': cpu_t_up[i:i+args.calib_batch_size]} 
                          for i in range(0, num_samples, args.calib_batch_size)]
                          
            epoch_pbar = tqdm(range(args.gradient_epochs), desc=f"Optimizing Joint SwiGLU ({name_gate} & {name_up})", leave=False)
            for epoch in epoch_pbar:
                epoch_loss = 0
                for b_idx in torch.randperm(len(pre_sliced)).tolist():
                    b_data = pre_sliced[b_idx]
                    batch_act = b_data['inp'].to(DEVICE, non_layering=True)
                    tgt_g = b_data['t_g'].to(DEVICE, non_layering=True)
                    tgt_u = b_data['t_u'].to(DEVICE, non_layering=True)
                    
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        out_g = svd_gate(batch_act)
                        out_u = svd_up(batch_act)
                        # SwiGLU activation applied to joint element-wise product
                        output = activation_fn(out_g) * out_u
                        
                        with torch.no_grad():
                            target = activation_fn(tgt_g) * tgt_u
                            target_f32 = target.float()
                            target_mags = torch.norm(target_f32, p=2, dim=-1)
                            mag_weights = target_mags / (target_mags.mean() + 1e-8)
                            target_scale = (target_f32 ** 2).mean() + 1e-8
                        
                        loss = loss_fn(output.float(), target_f32, mag_weights, target_scale)
                    
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(svd_gate.parameters()) + list(svd_up.parameters()), max_norm=5.0)
                    optimizer.step()
                    epoch_loss += loss.item()
                
                scheduler.step()
                epoch_pbar.set_postfix({'loss': f"{epoch_loss/len(pre_sliced):.4f}"})
            
            svd_gate.eval().bfloat16()
            svd_up.eval().bfloat16()
            replace_module_by_name(layer, name_gate, svd_gate)
            replace_module_by_name(layer, name_up, svd_up)
            
            del svd_gate, svd_up, mod_gate, mod_up, cpu_inputs, cpu_t_gate, cpu_t_up, pre_sliced, optimizer, loss_fn, scheduler
            gc.collect()
            torch.cuda.empty_cache()

    # Update our rolling states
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