import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
import bitsandbytes as bnb

# Suppress bitsandbytes deprecation warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="bitsandbytes")
warnings.filterwarnings("ignore", category=FutureWarning, message=".*This function is deprecated.*")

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

class WeightedMSELoss(nn.Module):
    def __init__(self, weights: torch.Tensor = None, reduction: str = 'mean'):
        super(WeightedMSELoss, self).__init__()
        self.reduction = reduction

        if weights is not None:
            self.register_buffer('weights', weights.view(1, 1, -1))
        else:
            self.weights = None

    def forward(self, inputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = (inputs - target) ** 2  

        if self.weights is not None:
            diff = diff * self.weights

        if self.reduction == 'mean':
            return diff.mean()
        elif self.reduction == 'sum':
            return diff.sum()
        elif self.reduction == 'none':
            return diff
        else:
            raise ValueError(f"Unsupported reduction '{self.reduction}'")
        
class HybridLoss(nn.Module):
    def __init__(self, alpha=0.5, weights=None, reduction='mean', return_separate=False):
        super(HybridLoss, self).__init__()
        self.alpha = alpha
        self.mse_loss = WeightedMSELoss(weights=weights, reduction=reduction)
        self.cosine_loss = nn.CosineSimilarity(dim=-1, eps=1e-8) # Explicit eps for safety
        self.return_separate = return_separate

    def forward(self, inputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 1. Directional Error
        cos_sim = self.cosine_loss(inputs, target)
        directional_error = 1.0 - cos_sim 
        
        with torch.no_grad():
            target_magnitude = torch.norm(target, p=2, dim=-1)
            # Add 1e-8 to prevent NaN crashes on zeroed-out batches
            magnitude_weights = target_magnitude / (target_magnitude.mean() + 1e-8) 

        weighted_directional_error = (directional_error * magnitude_weights).mean()

        # 2. Scale-Invariant MSE
        raw_mse = self.mse_loss(inputs, target)
        
        with torch.no_grad():
            # Calculate the variance/scale of the target to normalize the MSE
            # Adding 1e-8 prevents division by zero
            target_scale = (target ** 2).mean() + 1e-8
            
        normalized_mse = raw_mse / target_scale

        # 3. Blended Loss
        total_loss = self.alpha * normalized_mse + (1.0 - self.alpha) * weighted_directional_error

        if self.return_separate:
            return normalized_mse, weighted_directional_error, total_loss
        
        return total_loss
    
class FastHybridLoss(nn.Module):
    def __init__(self, alpha=0.5, weights=None):
        super(FastHybridLoss, self).__init__()
        self.alpha = alpha
        self.weights = weights # Channel importance weights
        self.cosine_loss = nn.CosineSimilarity(dim=-1, eps=1e-8)

    def forward(self, inputs: torch.Tensor, target: torch.Tensor, target_mag_weights: torch.Tensor, target_scale: torch.Tensor) -> torch.Tensor:
        # 1. Directional Error
        cos_sim = self.cosine_loss(inputs, target)
        directional_error = 1.0 - cos_sim 
        weighted_directional_error = (directional_error * target_mag_weights).mean()

        # 2. Scale-Invariant MSE
        diff = (inputs - target) ** 2  
        if self.weights is not None:
            diff = diff * self.weights
        
        normalized_mse = diff.mean() / target_scale

        return self.alpha * normalized_mse + (1.0 - self.alpha) * weighted_directional_error
