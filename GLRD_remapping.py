import torch
from torch import nn
import copy
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.activations import ACT2FN
from utils.utils import (replace_module_by_name, get_calib_train_data,
                   get_dobi_truncate, get_unique_path, load_eval_tokenized_dataset)
from modules.modules import DobiSVDLinearLayer, FastHybridLoss
from tqdm import tqdm
import os
import argparse
import gc
import time

# ---------------------------------------------------------------------------
# Activation families
# ---------------------------------------------------------------------------
SMOOTH_ACTIVATIONS = {
    "silu", "swish", "gelu", "gelu_new", "gelu_fast",
    "gelu_pytorch_tanh", "quick_gelu", "mish", "tanh", "sigmoid", 
    "leaky_relu", "elu"
}
HARD_ACTIVATIONS = {
    "relu", "relu6", "hardswish",
    "hardsigmoid", "hardtanh", "threshold",
}

# --- Argument Parsing ---
parser = argparse.ArgumentParser(description="Compress a Hugging Face model using Efficient GLRD.")
parser.add_argument('--model-name', type=str, default="huggyllama/llama-7b", help='Hugging Face model identifier')
parser.add_argument('--seqlen', type=int, default=2048, help='Sequence length for the model')
parser.add_argument('--ratio', type=float, default=0.6, help='Compression ratio target for SVD')
parser.add_argument('--calib-samples', type=int, default=256, help='Number of calibration samples')
parser.add_argument('--calib-dataset', type=str, default="wikitext2", help='Calibration dataset to use')
parser.add_argument('--calib-batch-size', type=int, default=10, help='Batch size for calibration gradient descent')
parser.add_argument('--gradient-epochs', type=int, default=50, help='Number of epochs for calibration')
parser.add_argument('--batch-size', type=int, default=1, help='Batch size for global data gathering')
parser.add_argument('--output-dir-base', type=str, default="results", help='Base directory to save results')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')

args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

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

# Dynamically map activation function (Handles LLaMA's SwiGLU, ViT's GELU, OPT's ReLU seamlessly)
act_type = (
    getattr(model.config, "hidden_act", None)
    or getattr(model.config, "activation_function", None)
)
activation_fn = ACT2FN[act_type] if (act_type and act_type in ACT2FN) else nn.Identity()
act_name      = act_type.lower() if act_type else ""
 
use_post_act_calibration = act_name in SMOOTH_ACTIVATIONS
is_hard_activation       = act_name in HARD_ACTIVATIONS
 
print(
    f"Activation: '{act_type}'  |  "
    f"post-act calibration={'enabled' if use_post_act_calibration else 'disabled'}"
    + (f"  (hard activation — Identity forced for all layers)" if is_hard_activation else "")
)

print("Loading calibration data...")
calib_data = get_calib_train_data(
    name=args.calib_dataset, tokenizer=tokenizer, seqlen=args.seqlen, 
    batch_size=args.batch_size, nsamples=args.calib_samples, seed=args.seed
)

losses_per_module = {}
completed_layers = set()

# --- THE ROLLING CLEAN STATE CALIBRATION ---
print("\n--- Starting Rolling Layer-wise Calibration ---")

print("Capturing initial embeddings and attention kwargs...")

clean_hidden_states = []
layer_kwargs = [] # Stores kwargs (like positional embeddings/masks) for each batch

class Catcher(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        # args[0] is always the hidden_states tensor
        clean_hidden_states.append(args[0].detach().cpu().bfloat16())
        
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
        raise ValueError("Catch Complete") # Abort the forward pass early!

# --- FIX: Keep model on CPU for the quick catch phase ---
model.eval()
transformer_blocks = model.model.layers

# Only move the necessary pre-block layers (like embeddings) to device
if hasattr(model, 'model'):
    if hasattr(model.model, 'embed_tokens'):
        model.model.embed_tokens.to(DEVICE)
    if hasattr(model.model, 'rotary_emb'):
        model.model.rotary_emb.to(DEVICE)

# Mount the catcher to the first block
original_block_0 = transformer_blocks[0]
transformer_blocks[0] = Catcher(original_block_0).to(DEVICE)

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
transformer_blocks[0] = original_block_0.to('cpu')
if hasattr(model, 'model'):
    if hasattr(model.model, 'embed_tokens'):
        model.model.embed_tokens.to('cpu')
    if hasattr(model.model, 'rotary_emb'):
        model.model.rotary_emb.to('cpu')
torch.cuda.empty_cache()

# Explicitly initialize noisy_hidden_states
noisy_hidden_states = [h.clone() for h in clean_hidden_states]

# Helper to move kwargs back to GPU during the block loop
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

# 2. Iterate block by block
for block_idx, block in enumerate(tqdm(transformer_blocks, desc="Processing Transformer Blocks")):
    block_name = f"model.layers.{block_idx}"
    
    linear_names_in_block = []
    for sub_name, module in block.named_modules():
        if isinstance(module, nn.Linear):
            linear_names_in_block.append(f"{block_name}.{sub_name}")

    block.to(DEVICE).eval()
    
    # Deepcopy into clean_block to prevent target corruption
    clean_block = copy.deepcopy(block).to(DEVICE).eval()
    
    # Find all linear layers strictly relative to this block (e.g., "self_attn.q_proj")
    linear_sub_names = [name for name, module in block.named_modules() if isinstance(module, nn.Linear)]

    # ---------------------------------------------------------
    # PRE-STEP: Compute pristine inputs for the NEXT block
    # We do this BEFORE altering any layers in the current block!
    # ---------------------------------------------------------
    next_clean_states = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for i in range(len(clean_hidden_states)):
            batch_hidden = clean_hidden_states[i].to(DEVICE)
            current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
            block_out = clean_block(batch_hidden, **current_kwargs)[0] 
            next_clean_states.append(block_out.cpu().bfloat16())

    # ---------------------------------------------------------
    # ON-THE-FLY CALIBRATION LOOP (No Disk I/O)
    # ---------------------------------------------------------
    for relative_name in linear_sub_names:
        full_name = f"{block_name}.{relative_name}"
        
        module = block.get_submodule(relative_name)
        clean_module = clean_block.get_submodule(relative_name)
        
        # 1. On-The-Fly Activation & Target Gathering
        layer_activations = []
        layer_targets = [] 
        running_importance = torch.zeros(module.out_features, dtype=torch.float32)
        
        def get_hook_activations():
            def hook(mod, inp, out):
                layer_activations.append(inp[0].detach().cpu().bfloat16())
            return hook
            
        def get_hook_targets():
            def hook(mod, inp, out):
                out_tensor = out.detach().cpu()
                if out_tensor.dim() == 2: 
                    out_tensor = out_tensor.view(1, args.seqlen, -1)
                
                layer_targets.append(out_tensor.bfloat16()) 
                running_importance.add_(out_tensor.abs().mean(dim=(0, 1)).float())
            return hook
            
        hook_handle_act = module.register_forward_hook(get_hook_activations())
        hook_handle_tgt = clean_module.register_forward_hook(get_hook_targets())
        
        # Run the fast forward passes just for this layer
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for i in range(len(clean_hidden_states)):
                current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
                
                # Get activations from active block using noisy inputs
                batch_noisy = noisy_hidden_states[i].to(DEVICE)
                _ = block(batch_noisy, **current_kwargs) 
                
                # Get targets from clean block using clean inputs
                batch_clean = clean_hidden_states[i].to(DEVICE)
                _ = clean_block(batch_clean, **current_kwargs)
                
        hook_handle_act.remove()
        hook_handle_tgt.remove()
        
        # Finalize Importance (This is where imp_weights is safely created!)
        imp_weights = running_importance / len(clean_hidden_states)
        imp_weights = imp_weights / imp_weights.max()
        imp_weights = torch.clamp(imp_weights, min=0.01).to(DEVICE)

        del running_importance
        gc.collect()
        torch.cuda.empty_cache()
        
        # 2. SVD Initialization
        module.to(DEVICE).float()
        W = module.weight.data.clone().to(DEVICE)
        b = module.bias.data.clone().to(DEVICE) if getattr(module, 'bias', None) is not None else None

        out_features, in_features = W.shape
        low_rank = get_dobi_truncate(in_features, out_features, args.ratio)
        print(f"Calibrating {full_name} | Original: {W.shape} | Low-Rank: {low_rank}")
        U, S, VT = torch.linalg.svd(W, full_matrices=False)
        
        # Dobi SVD combining factors
        usigma = U[:, :low_rank] * S[:low_rank].unsqueeze(0)
        vt_param = VT[:low_rank, :]
        
        svd_layer = DobiSVDLinearLayer(
            vt_parameter=vt_param,
            u_parameter=usigma,
            bias=b,
        ).to(DEVICE).train()

        # 3. Optimization Setup
        is_gate_layer = "mlp.gate_proj" in relative_name or "fc1" in relative_name
        activation = activation_fn if (is_gate_layer and use_post_act_calibration) else nn.Identity()

        optimizer = torch.optim.AdamW(svd_layer.parameters(), lr=5e-4, weight_decay=1e-3, fused=True)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.gradient_epochs, eta_min=1e-6)
        
        # Pass the cleanly calculated imp_weights straight to the loss
        loss_fn = FastHybridLoss(alpha=0.5, weights=imp_weights).to(DEVICE)
        
        cpu_inputs = torch.cat(layer_activations, dim=0).pin_memory()
        cpu_targets = torch.cat(layer_targets, dim=0).pin_memory()
        del layer_activations, layer_targets
        gc.collect()
        
        num_samples = cpu_inputs.size(0)
        batch_size = args.calib_batch_size 
        
        pre_sliced_batches = []
        for i in range(0, num_samples, batch_size):
            pre_sliced_batches.append({
                'inp': cpu_inputs[i : i + batch_size],
                'tgt': cpu_targets[i : i + batch_size]
            })
        num_batches = len(pre_sliced_batches)
        
        # 4. Calibration Loop
        loss_log = []
        epoch_pbar = tqdm(range(args.gradient_epochs), desc=f"Optimizing {relative_name}", leave=False)
        for epoch in epoch_pbar:
            epoch_loss = 0
            
            batch_order = torch.randperm(num_batches).tolist()
            
            for b_idx in batch_order:
                b_data = pre_sliced_batches[b_idx]
                
                # Async transfer to GPU
                batch_act = b_data['inp'].to(DEVICE, non_blocking=True)
                batch_tgt = b_data['tgt'].to(DEVICE, non_blocking=True)
                
                optimizer.zero_grad(set_to_none=True) 
                
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    output = activation(svd_layer(batch_act))
                    
                    # 🚀 MATH ON GPU FIX: Zero RAM Spikes! 🚀
                    with torch.no_grad():
                        target = activation(batch_tgt)
                        target_magnitudes = torch.norm(target, p=2, dim=-1)
                        mag_weights = target_magnitudes / (target_magnitudes.mean() + 1e-8)
                        target_scale = (target ** 2).mean() + 1e-8
                        
                    loss = loss_fn(output, target, mag_weights, target_scale)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(svd_layer.parameters(), max_norm=5.0)
                optimizer.step()
                epoch_loss += loss.item()
                
                # Cleanup loop tensors strictly
                del batch_act, batch_tgt, output, target, loss, target_magnitudes, mag_weights
            
            scheduler.step()

            avg_epoch_loss = epoch_loss / num_batches
            loss_log.append(avg_epoch_loss)
            epoch_pbar.set_postfix({'loss': f"{avg_epoch_loss:.4f}"})
            

        losses_per_module[full_name] = loss_log[-1]
        
        # FINAL STEP: Pack to quantized Dobi-SVD footprint before exiting block
        svd_layer.pack()
        
        svd_layer.eval().bfloat16()
        replace_module_by_name(block, relative_name, svd_layer)
        completed_layers.add(full_name)
        
        # Surgical Memory Cleanup
        del svd_layer, module, W, U, S, VT, cpu_inputs, cpu_targets, pre_sliced_batches, imp_weights, optimizer, loss_fn
        gc.collect()
        torch.cuda.empty_cache()

    # ---------------------------------------------------------
    # POST-STEP: Compute NOISY inputs for the NEXT block
    # (Using the NOW COMPRESSED current block and noisy inputs)
    # ---------------------------------------------------------
    next_noisy_states = []
    
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for i in range(len(noisy_hidden_states)):
            batch_hidden = noisy_hidden_states[i].to(DEVICE)
            current_kwargs = move_kwargs_to_device(layer_kwargs[i], DEVICE)
            # block is now compressed!
            block_out = block(batch_hidden, **current_kwargs)[0]
            next_noisy_states.append(block_out.cpu().bfloat16())

    # Update our rolling states
    clean_hidden_states = next_clean_states
    noisy_hidden_states = next_noisy_states 
    
    del next_clean_states, next_noisy_states, clean_block
    torch.cuda.empty_cache()
    block.to('cpu')

del clean_hidden_states, layer_kwargs
gc.collect()

print("\n--- Layer-wise Calibration Complete ---")

print("\n--- Phase 3: Finalization & Evaluation ---")

filename = f"glrd_remapping_{args.model_name.split('/')[-1]}_r{args.ratio}_g{args.gradient_epochs}_cb{args.calib_batch_size}"
save_path = get_unique_path(f"{args.output_dir_base}/{filename}.pt")
torch.save({'model_state_dict': model.state_dict(), 'compressed_layers': completed_layers}, save_path)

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

# Calculate final PPL
model.eval().bfloat16().to(DEVICE)
loader = load_eval_tokenized_dataset(tokenizer, seq_len=model.config.max_position_embeddings, batch_size=4)
nlls = []

with torch.no_grad():
    for batch in tqdm(loader, desc="Calculating Final PPL"):
        batch = batch.to(DEVICE)
        logits = model(input_ids=batch, use_cache=False).logits
        if torch.isfinite(logits).all():
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = batch[:, 1:].contiguous()
            loss = nn.CrossEntropyLoss(reduction='none')(
                shift_logits.view(-1, shift_logits.size(-1)), 
                shift_labels.view(-1)
            )
            nlls.append(loss.cpu())

ppl = torch.exp(torch.cat(nlls).mean()).item()
final_params = sum(p.numel() for p in model.parameters())

print(f"\nModel size after compression (fp16): {final_params * 2 / (1024 ** 3):.2f} GB")
print(f"Compression ratio: {final_params / og_num_params:.2f}")
print(f"Final Perplexity: {ppl}")