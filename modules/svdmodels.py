# SVD MODELS

import torch.nn as nn
import torch
from modules.modules import SVDLinearLayer, DobiSVDLinearLayer, SplitSVD_QKV, FusedSVD_GateUp
from utils.utils import replace_module_by_name, get_truncate, get_dobi_truncate, resolve_dynamic_rank
from tqdm import tqdm
from utils.quantize_llm import quantize_linear_layer
import math

class SVDModel(nn.Module):
    def __init__(self, model, ratio=0.6, low_rank_dict=None):
        super(SVDModel, self).__init__()
        self.model = model
        self.ratio = ratio
        self.low_rank_dict = low_rank_dict

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)
    
    @classmethod
    def load_model(cls, model, ratio=0.6, 
                   model_path=None, 
                   quantization_bits=None, 
                   low_rank_dict=None,
                    SEQLEN=2048):
        instance = cls(model, ratio, low_rank_dict)
        
        print(f"Loading model from {model_path}")
        model_file = torch.load(model_path, map_location='cpu')
        
        state_dict = None
        compressed_layers = None
        
        if isinstance(model_file, dict):
            if 'model_state_dict' in model_file:
                state_dict = model_file['model_state_dict']
                compressed_layers = model_file.get('compressed_layers', None)
            else:
                state_dict = model_file
        else:
            state_dict = model_file

        # Pre-collect all linear layers to replace (excluding lm_head)
        modules_to_replace = [] 
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and name != "lm_head":
                is_compressed = False
                if compressed_layers is not None:
                    if name in compressed_layers:
                        is_compressed = True
                else:
                    # Fallback: check if state_dict has SVD keys for this layer
                    u_key = f"{name}.u_linear.weight"
                    split_u_key = f"{name}.svd_q.u_linear.weight"
                    if u_key in state_dict or split_u_key in state_dict:
                        is_compressed = True
                
                if is_compressed:
                    modules_to_replace.append((name, module))
        
        # Replace original modules with SVD modules
        for name, module in tqdm(modules_to_replace, desc="Replacing modules"):
            # Get the original weights and bias
            W = module.weight.data
            b = module.bias.data if module.bias is not None else None
            
            out_features, in_features = W.shape
            
            # Determine if this is a SplitSVD_QKV module
            split_u_key = f"{name}.svd_q.u_linear.weight"
            if split_u_key in state_dict:
                num_heads = model.config.num_attention_heads
                hidden_size = model.config.hidden_size
                head_size = hidden_size // num_heads
                
                def create_dummy_svd(part_name):
                    p_u_key = f"{name}.{part_name}.u_linear.weight"
                    p_vt_key = f"{name}.{part_name}.vt_linear.weight"
                    p_b_key = f"{name}.{part_name}.u_linear.bias"
                    
                    rank = state_dict[p_u_key].shape[1]
                    out_f = state_dict[p_u_key].shape[0]
                    in_f = state_dict[p_vt_key].shape[1]
                    bias_tensor = torch.empty(out_f, device='meta') if p_b_key in state_dict else None
                    
                    vt_param = torch.empty(rank, in_f, device='meta')
                    u_param = torch.empty(out_f, rank, device='meta')
                    return SVDLinearLayer(vt_param, u_param, bias=bias_tensor, from_savepoint=True)

                svd_q = create_dummy_svd("svd_q")
                svd_k = create_dummy_svd("svd_k")
                svd_v = create_dummy_svd("svd_v")
                
                svd_layer = SplitSVD_QKV(svd_q, svd_k, svd_v, num_heads, head_size)
                replace_module_by_name(model, name, svd_layer)
                continue

            # Determine if this is a FusedSVD_GateUp module
            fused_gate_u_key = f"{name}.svd_gate.u_linear.weight"
            if fused_gate_u_key in state_dict:
                def create_dummy_svd_gateup(part_name):
                    p_u_key = f"{name}.{part_name}.u_linear.weight"
                    p_vt_key = f"{name}.{part_name}.vt_linear.weight"
                    p_b_key = f"{name}.{part_name}.u_linear.bias"
                    
                    rank = state_dict[p_u_key].shape[1]
                    out_f = state_dict[p_u_key].shape[0]
                    in_f = state_dict[p_vt_key].shape[1]
                    bias_tensor = torch.empty(out_f, device='meta') if p_b_key in state_dict else None
                    
                    vt_param = torch.empty(rank, in_f, device='meta')
                    u_param = torch.empty(out_f, rank, device='meta')
                    return SVDLinearLayer(vt_param, u_param, bias=bias_tensor, from_savepoint=True)

                svd_gate = create_dummy_svd_gateup("svd_gate")
                svd_up = create_dummy_svd_gateup("svd_up")
                
                svd_layer = FusedSVD_GateUp(svd_gate, svd_up)
                replace_module_by_name(model, name, svd_layer)
                continue

            # Determine the low rank
            u_key = f"{name}.u_linear.weight"
            if u_key in state_dict:
                 rank = state_dict[u_key].shape[1]
                 low_rank = rank
            elif low_rank_dict is not None:
                low_rank = resolve_dynamic_rank(name, in_features, out_features, low_rank_dict, ratio, SEQLEN)
            else:
                low_rank = get_truncate(in_features, out_features, ratio)
            # SVD needs a vt parameter and a u_parameter, we can create a dummy ones to initialize the SVD layer and the load the weights later
            # Create dummy parameters for SVD layer
            vt_parameter = torch.empty(low_rank, in_features, device='meta')
            u_parameter = torch.empty(out_features, low_rank, device='meta')
            # Create the SVD layer
            svd_layer = SVDLinearLayer(
                vt_parameter=vt_parameter,
                u_parameter=u_parameter,
                bias=b,
                from_savepoint=True
            )
        
            # Replace the original layer with the SVD layer
            replace_module_by_name(model, name, svd_layer)
            
        # Load the model state dict
        
        if quantization_bits is not None:
            # Pre-collect modules for quantization
            modules_to_quantize = [
                (name, module) for name, module in model.named_modules()
                if isinstance(module, nn.Linear) and name != "lm_head"
            ]
            
            for name, module in tqdm(modules_to_quantize, desc="Quantizing layers"):
                # Create the quantized layer
                qlayer = quantize_linear_layer(module, 
                                               bits=quantization_bits, 
                                               threshold=6.0,
                                               from_savepoint=True)
                
                # Replace the original layer with the quantized layer
                replace_module_by_name(model, name, qlayer)
        
        instance.model.load_state_dict(state_dict, strict=False)
        instance.model.eval()
        
        # Cleanup
        del state_dict
        del model_file
        import gc
        gc.collect()
        
        return instance.model

    @classmethod
    def load_dobi_model(cls, model, ratio=0.6, 
                   model_path=None, 
                   quantization_bits=None, 
                   low_rank_dict=None,
                   SEQLEN=2048):
        instance = cls(model, ratio, low_rank_dict)
        
        print(f"Loading Dobi model from {model_path}")
        model_file = torch.load(model_path, map_location='cpu')
        
        state_dict = None
        compressed_layers = None
        
        if isinstance(model_file, dict):
            if 'model_state_dict' in model_file:
                state_dict = model_file['model_state_dict']
                compressed_layers = model_file.get('compressed_layers', None)
            else:
                state_dict = model_file
        else:
            state_dict = model_file

        # Pre-collect all linear layers to replace (excluding lm_head)
        modules_to_replace = [] 
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and name != "lm_head":
                is_compressed = False
                if compressed_layers is not None:
                    if name in compressed_layers:
                        is_compressed = True
                else:
                    # Fallback: check if state_dict has SVD keys for this layer
                    u_key = f"{name}.us_quan"
                    if u_key in state_dict:
                        is_compressed = True
                
                if is_compressed:
                    modules_to_replace.append((name, module))
        
        # Replace original modules with SVD modules
        for name, module in tqdm(modules_to_replace, desc="Replacing modules with DobiSVD"):
            W = module.weight.data
            b = module.bias.data if module.bias is not None else None
            
            out_features, in_features = W.shape
            
            # Determine the low rank
            u_key = f"{name}.us_quan"
            if u_key in state_dict:
                 rank = state_dict[u_key].shape[0]
                 low_rank = rank
            elif low_rank_dict is not None:
                low_rank = resolve_dynamic_rank(name, in_features, out_features, low_rank_dict, ratio, SEQLEN, fallback_type='dobi')
            else:
                low_rank = get_dobi_truncate(in_features, out_features, ratio)
            
            vt_parameter = torch.empty(low_rank, in_features, device='meta')
            u_parameter = torch.empty(out_features, low_rank, device='meta')
            
            svd_layer = DobiSVDLinearLayer(
                vt_parameter=vt_parameter,
                u_parameter=u_parameter,
                bias=b,
                from_savepoint=True
            )
        
            replace_module_by_name(model, name, svd_layer)
            
        if quantization_bits is not None:
            modules_to_quantize = [
                (name, module) for name, module in model.named_modules()
                if isinstance(module, nn.Linear) and name != "lm_head"
            ]
            
            for name, module in tqdm(modules_to_quantize, desc="Quantizing layers"):
                qlayer = quantize_linear_layer(module, 
                                               bits=quantization_bits, 
                                               threshold=6.0,
                                               from_savepoint=True)
                replace_module_by_name(model, name, qlayer)
        
        instance.model.load_state_dict(state_dict, strict=False)
        instance.model.eval()
        
        # Cleanup
        del state_dict
        del model_file
        import gc
        gc.collect()
        
        return instance.model