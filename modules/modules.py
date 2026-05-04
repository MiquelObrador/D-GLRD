import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
import bitsandbytes as bnb

# Suppress bitsandbytes deprecation warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="bitsandbytes")
warnings.filterwarnings("ignore", category=FutureWarning, message=".*This function is deprecated.*")

class Catcher(nn.Module):
    """
    Module hook to capture initial layer hidden states, positional arguments, and kwargs
    for layer-wise calibration of transformer architectures.
    """
    def __init__(self, module, hidden_states_list, kwargs_list, args_list):
        super().__init__()
        self.module = module
        self.hidden_states_list = hidden_states_list
        self.kwargs_list = kwargs_list
        self.args_list = args_list
        self.caught_args = None

    def forward(self, *args, **kwargs):
        # args[0] is always the hidden_states tensor
        self.hidden_states_list.append(args[0].detach().cpu().bfloat16())
        # Preserve any positional args after hidden_states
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
                
        self.kwargs_list.append(cpu_kwargs)
        # Capture positional args on CPU alongside kwargs
        cpu_args = []
        for v in self.caught_args:
            if isinstance(v, torch.Tensor):
                cpu_args.append(v.detach().cpu())
            elif isinstance(v, tuple):
                cpu_args.append(tuple(t.detach().cpu() if isinstance(t, torch.Tensor) else t for t in v))
            else:
                cpu_args.append(v)
        self.args_list.append(tuple(cpu_args))
        raise ValueError("Catch Complete") # Abort the forward pass early!

def DOBI_dequantize(us_quan, vt_quan, us_absmax, vt_absmax, tuple_info, code=None, target_dtype=torch.float16):
    if code is None:
        code = bnb.functional.create_dynamic_map().to(us_quan.device)

    us_absmax = us_absmax.to(torch.float32).to(us_quan.device).squeeze(-1)  # ← squeeze to (k,)
    vt_absmax = vt_absmax.to(torch.float32).to(us_quan.device).squeeze(-1)  # ← squeeze to (k,)

    dequan_us = bnb.functional.dequantize_no_absmax(us_quan, code=code)   # (k, min_feat)
    dequan_us = dequan_us.T * us_absmax                                     # (min_feat, k) * (k,) ✓

    dequan_vt = bnb.functional.dequantize_no_absmax(vt_quan, code=code)   # (k, min_feat)
    dequan_vt = dequan_vt * vt_absmax.unsqueeze(-1)                        # (k, min_feat) * (k, 1) ✓
    # Note: diag(vt_absmax) @ dequan_vt is equivalent to vt_absmax.unsqueeze(-1) * dequan_vt
    # but avoids materializing an unnecessary (k, k) diagonal matrix

    if tuple_info is not None:
        if tuple_info[0] == "us":
            dequan_us = torch.cat((dequan_us, tuple_info[1].to(us_quan.device)), dim=0)
        elif tuple_info[0] == "vt":
            dequan_vt = torch.cat((dequan_vt, tuple_info[1].to(us_quan.device)), dim=1)

    return dequan_us.to(target_dtype), dequan_vt.to(target_dtype)

class SVDLinearLayer(nn.Module):
    def __init__(self, vt_parameter, u_parameter, bias=None,
                 from_savepoint=False):
        """
        Args:
            vt_parameter: Tensor of shape (low_rank, in_features) for Vt matrix.
            u_parameter: Tensor of shape (out_features, low_rank) for U matrix.
            bias: Optional bias tensor of shape (out_features,).
            from_savepoint: If True, initializes the layer with random weights.
        """
        super(SVDLinearLayer, self).__init__()
        
        # 1. Skip expensive initialization if loading from a savepoint
        init_device = 'meta' if from_savepoint else None
        
        self.vt_linear = nn.Linear(vt_parameter.shape[1], 
                                   vt_parameter.shape[0], 
                                   bias=False,
                                   device=init_device)
        
        self.u_linear = nn.Linear(u_parameter.shape[1], 
                                   u_parameter.shape[0], 
                                   bias=True if bias is not None else False,
                                   device=init_device)
        
        if from_savepoint:
            # 2. Instantly allocate uninitialized CPU memory so load_state_dict works normally
            self.vt_linear.to_empty(device='cpu')
            self.u_linear.to_empty(device='cpu')
            return
        
        self.vt_linear.weight.data.copy_(vt_parameter)
        if bias is not None:
            self.u_linear.bias.data.copy_(bias)
        self.u_linear.weight.data.copy_(u_parameter)
        
    def forward(self, x):
        """ 
        Args:
            x: Tensor of shape (batch_size, seq_len, in_features) or (seq_len, in_features)
        Returns:
            Tensor of shape (batch_size, seq_len, out_features)
        """
        if x.dim() == 2:  # Add batch dimension if missing.
            x = x.unsqueeze(0)
        return self.u_linear(self.vt_linear(x))

class DobiSVDLinearLayer(nn.Module):
    def __init__(self, vt_parameter, u_parameter, bias=None, from_savepoint=False):
        super(DobiSVDLinearLayer, self).__init__()
        self.is_packed = False
        
        self.out_features, self.low_rank = u_parameter.shape
        self.low_rank_2, self.in_features = vt_parameter.shape

        if from_savepoint:
            self.is_packed = True
            # Dobi-SVD footprint: max(in, out) x k
            # Need to initialize empty parameters to allow load_state_dict
            min_feat = min(self.out_features, self.in_features)
            self.us_quan = nn.Parameter(torch.empty(self.low_rank, min_feat, dtype=torch.uint8), requires_grad=False)
            self.vt_quan = nn.Parameter(torch.empty(self.low_rank, min_feat, dtype=torch.uint8), requires_grad=False)
            self.us_absmax = nn.Parameter(torch.empty(self.low_rank, dtype=torch.float16), requires_grad=False)
            self.vt_absmax = nn.Parameter(torch.empty(self.low_rank, dtype=torch.float16), requires_grad=False)
            if self.out_features > self.in_features:
                self.tuple_info_type = "us"
                self.tuple_info_tensor = nn.Parameter(torch.empty((self.out_features - min_feat, self.low_rank), dtype=torch.float16), requires_grad=False)
            elif self.in_features > self.out_features:
                self.tuple_info_type = "vt"
                self.tuple_info_tensor = nn.Parameter(torch.empty((self.low_rank, self.in_features - min_feat), dtype=torch.float16), requires_grad=False)
            else:
                self.tuple_info_type = None
                self.register_parameter('tuple_info_tensor', None)

            if bias is not None:
                self.bias = nn.Parameter(torch.empty(self.out_features, dtype=torch.float16))
            else:
                self.register_parameter('bias', None)
            return

        self.vt_parameter = nn.Parameter(vt_parameter)
        self.u_parameter = nn.Parameter(u_parameter)
        if bias is not None:
            self.bias = nn.Parameter(bias)
        else:
            self.register_parameter('bias', None)
            
    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(0)
            
        if self.is_packed:
            # Reconstruct us_quan, vt_quan on the fly
            tuple_info = None
            if hasattr(self, "tuple_info_type") and self.tuple_info_type is not None:
                tuple_info = (self.tuple_info_type, self.tuple_info_tensor)
                
            dequan_us, dequan_vt = DOBI_dequantize(
                self.us_quan, self.vt_quan, self.us_absmax, self.vt_absmax, tuple_info,
                target_dtype=x.dtype
            )
            
            out = F.linear(x, dequan_vt)
            out = F.linear(out, dequan_us, self.bias)
            return out
        else:
            out = F.linear(x, self.vt_parameter)
            out = F.linear(out, self.u_parameter, self.bias)
            return out

    def pack(self):
        if self.is_packed:
            return
        self.is_packed = True

        u_mat  = self.u_parameter.data.float()   # (out, k)  — calibrated U*S
        vt_mat = self.vt_parameter.data.float()  # (k, in)   — calibrated V^T

        code = bnb.functional.create_dynamic_map().to(u_mat.device)

        us_absmax_list, us_quan_list = [], []
        vt_absmax_list, vt_quan_list = [], []

        out_features, low_rank = u_mat.shape
        low_rank_2, in_features = vt_mat.shape

        min_feat = min(out_features, in_features)
        orig_part = None

        for i in range(low_rank):
            # Quantize U column (or truncated column)
            u_col = u_mat[:min_feat, i]
            q, (absmax, _) = bnb.functional.quantize(u_col, code=code)
            us_quan_list.append(q)
            us_absmax_list.append(absmax)

            # Quantize VT row (or truncated row)
            vt_row = vt_mat[i, :min_feat]
            q, (absmax, _) = bnb.functional.quantize(vt_row, code=code)
            vt_quan_list.append(q)
            vt_absmax_list.append(absmax)

        self.us_quan   = nn.Parameter(torch.stack(us_quan_list,   dim=0), requires_grad=False)
        self.vt_quan   = nn.Parameter(torch.stack(vt_quan_list,   dim=0), requires_grad=False)
        self.us_absmax = nn.Parameter(torch.stack(us_absmax_list, dim=0).squeeze(-1).to(torch.float16), requires_grad=False)
        self.vt_absmax = nn.Parameter(torch.stack(vt_absmax_list, dim=0).squeeze(-1).to(torch.float16), requires_grad=False)

        # Store overflow parts (for rectangular matrices) in float16
        if out_features > in_features:
            self.tuple_info_type = "us"
            # u_mat[min_feat:, :] is (out_features - min_feat, low_rank) — correct as-is
            self.tuple_info_tensor = nn.Parameter(
                u_mat[min_feat:, :].to(torch.float16), requires_grad=False  # ← no .T
            )
        elif in_features > out_features:
            self.tuple_info_type = "vt"
            # vt_mat[:, min_feat:] is (low_rank, in_features - min_feat) — already correct
            self.tuple_info_tensor = nn.Parameter(
                vt_mat[:, min_feat:].to(torch.float16), requires_grad=False
            )
        else:
            self.tuple_info_type = None
            self.register_parameter("tuple_info_tensor", None)

        del self.u_parameter, self.vt_parameter
    
class FastHybridLoss(nn.Module):
    def __init__(self, alpha=0.5, weights=None, base_loss="mse", huber_delta=1.0):
        super(FastHybridLoss, self).__init__()
        self.alpha = alpha
        self.weights = weights # Channel importance weights
        self.base_loss = base_loss
        self.huber_delta = huber_delta
        self.cosine_loss = nn.CosineSimilarity(dim=-1, eps=1e-8)

    def forward(self, inputs: torch.Tensor, target: torch.Tensor, target_mag_weights: torch.Tensor, target_scale: torch.Tensor) -> torch.Tensor:
        # 1. Directional Error
        cos_sim = self.cosine_loss(inputs, target)
        directional_error = 1.0 - cos_sim 
        weighted_directional_error = (directional_error * target_mag_weights).mean()

        # 2. Scale-Invariant Base Loss (MSE or Huber)
        if self.base_loss == "huber":
            diff_abs = torch.abs(inputs - target)
            diff = torch.where(diff_abs < self.huber_delta, 0.5 * (diff_abs ** 2), self.huber_delta * (diff_abs - 0.5 * self.huber_delta))
        else:
            diff = (inputs - target) ** 2  
            
        if self.weights is not None:
            diff = diff * self.weights
        
        normalized_base_loss = diff.mean() / target_scale

        return self.alpha * normalized_base_loss + (1.0 - self.alpha) * weighted_directional_error


class SplitSVD_QKV(nn.Module):
    def __init__(self, svd_q, svd_k, svd_v, num_heads, head_size):
        super().__init__()
        self.svd_q = svd_q
        self.svd_k = svd_k
        self.svd_v = svd_v
        self.num_heads = num_heads
        self.head_size = head_size
        
    def forward(self, x):
        q = self.svd_q(x) 
        k = self.svd_k(x)
        v = self.svd_v(x)
        
        q_res = q.view(*q.shape[:-1], self.num_heads, 1, self.head_size)
        k_res = k.view(*k.shape[:-1], self.num_heads, 1, self.head_size)
        v_res = v.view(*v.shape[:-1], self.num_heads, 1, self.head_size)
        
        qkv = torch.cat([q_res, k_res, v_res], dim=-2)
        qkv = qkv.view(*q.shape[:-1], -1) 
        return qkv


class FusedSVD_GateUp(nn.Module):
    """Drop-in replacement for a fused gate_up_proj linear.

    The original weight has shape ``[2 * intermediate, hidden]``.  After
    compression we store two independent SVD layers (gate and up halves) and
    concatenate their outputs so the output shape is identical to the original.
    """
    def __init__(self, svd_gate: SVDLinearLayer, svd_up: SVDLinearLayer):
        super().__init__()
        self.svd_gate = svd_gate
        self.svd_up = svd_up

    def forward(self, x):
        gate_out = self.svd_gate(x)   # [..., intermediate]
        up_out   = self.svd_up(x)     # [..., intermediate]
        return torch.cat([gate_out, up_out], dim=-1)  # [..., 2 * intermediate]
