import torch
import torch.nn as nn
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader, TensorDataset
import os
import random


def get_transformer_layers(m):
    """
    Robustly extract transformer layers for different model families.
    """
    if hasattr(m, "model") and hasattr(m.model, "layers"):
        return m.model.layers, "model.layers"
    if hasattr(m, "model") and hasattr(m.model, "decoder") and hasattr(m.model.decoder, "layers"):
        return m.model.decoder.layers, "model.decoder.layers"
    if hasattr(m, "encoder") and hasattr(m.encoder, "layer"):
        return m.encoder.layer, "encoder.layer"
    if hasattr(m, "gpt_neox") and hasattr(m.gpt_neox, "layers"):
        return m.gpt_neox.layers, "gpt_neox.layers"
    raise AttributeError("Unable to locate transformer layer list on this model.")

def move_kwargs_to_device(kwargs, device):
    """Helper to move kwargs strictly to requested device."""
    new_kwargs = {}
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor):
            new_kwargs[k] = v.to(device)
        elif isinstance(v, tuple):
            new_kwargs[k] = tuple(t.to(device) if isinstance(t, torch.Tensor) else t for t in v)
        else:
            new_kwargs[k] = v
    return new_kwargs

def move_args_to_device(args_list, device):
    """Helper to move positional args strictly to requested device."""
    new_args = []
    for v in args_list:
        if isinstance(v, torch.Tensor):
            new_args.append(v.to(device))
        elif isinstance(v, tuple):
            new_args.append(tuple(t.to(device) if isinstance(t, torch.Tensor) else t for t in v))
        else:
            new_args.append(v)
    return tuple(new_args)

def replace_module_by_name(root_module, module_full_name, new_module):
    """
    Replaces a module inside root_module given its full name (e.g. "layer1.conv").
    """
    name_parts = module_full_name.split('.')
    parent = root_module
    # Traverse to the parent of the target module.
    for part in name_parts[:-1]:
        parent = getattr(parent, part)
    # Replace the target module.
    setattr(parent, name_parts[-1], new_module)
    
class CustomDictDataset(Dataset):
    """
    A custom PyTorch Dataset that returns a dictionary with specified keys.

    Args:
        data_dict (dict): A dictionary where keys are strings (e.g., 'input_ids')
                          and values are lists or tensors of the data.
    """
    def __init__(self, data_dict):
        self.data = {key: torch.as_tensor(value) for key, value in data_dict.items()}
        self.keys = list(data_dict.keys())
        self._len = len(self.data[self.keys[0]])

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        return {key: self.data[key][idx] for key in self.keys}

def get_calib_train_data(name, tokenizer, nsamples, seqlen=2048, seed=3, batch_size=1, dataset_cache_dir=None):
    """
    Returns a DataLoader for calibration training data where each item is a dictionary.

    Args:
        name (str): The name of the dataset to use ('c4', 'ptb', 'wikitext2').
        tokenizer: The tokenizer to use for encoding the text.
        nsamples (int): The number of samples to generate.
        seqlen (int, optional): The sequence length of each sample. Defaults to 2048.
        seed (int, optional): The random seed for reproducibility. Defaults to 3.
        batch_size (int, optional): The batch size for the DataLoader. Defaults to 1.
        dataset_cache_dir (str, optional): The directory to cache the dataset. Defaults to None.

    Returns:
        torch.utils.data.DataLoader: A DataLoader containing the calibration data as dictionaries.
    """
    random.seed(seed)
    
    cache_dir = "cache"
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
        
    vocab_size = getattr(tokenizer, 'vocab_size', 0)
    cache_file = os.path.join(cache_dir, f"{name}_{nsamples}_{seqlen}_{seed}_{vocab_size}_dict.pt")

    if os.path.exists(cache_file):
        print(f"Loading cached dataset from {cache_file}")
        data_dict = torch.load(cache_file)
    else:
        print("Generating and caching dataset...")
        if name == "c4":
            traindata = load_dataset("json", data_files="utils/c4-train.json")['train']
            text_data = "\n\n".join(traindata["text"])
        elif name == "ptb":
            traindata = load_dataset('ptb_text_only', 'penn_treebank', split='train', cache_dir=dataset_cache_dir)
            text_data = "\n\n".join(traindata["sentence"])
        elif name == "wikitext2":
            traindata = load_dataset("wikitext", "wikitext-2-raw-v1", split="train", cache_dir=dataset_cache_dir)
            text_data = "\n\n".join(traindata["text"])
        else:
            raise NotImplementedError

        all_input_ids = []
        all_attention_masks = []
        
        for _ in range(nsamples):
            while True:
                i = random.randint(0, len(text_data) - seqlen * 10 - 1)
                j = i + seqlen * 10
                encoded_text = tokenizer(text_data[i:j], return_tensors="pt")
                
                if encoded_text.input_ids.shape[1] >= seqlen:
                    inp = encoded_text.input_ids[:, :seqlen]
                    attention_mask = torch.ones_like(inp)
                    all_input_ids.append(inp)
                    all_attention_masks.append(attention_mask)
                    break
        
        data_dict = {
            'input_ids': torch.cat(all_input_ids, dim=0),
            'attention_mask': torch.cat(all_attention_masks, dim=0)
        }
        
        torch.save(data_dict, cache_file)

    dataset = CustomDictDataset(data_dict)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def load_eval_tokenized_dataset(tokenizer,
                           dataset_name: str = 'wikitext-2-raw-v1',
                           seq_len: int = 2048,
                           batch_size: int = 4):
    """
    Load and tokenize a variety of NLP datasets with reproducible sampling.

    Args:
        tokenizer: a HuggingFace tokenizer instance
        dataset_name: config name or subset identifier (e.g. 'wikitext-2-raw-v1', 'penn_treebank')
        seq_len: sequence length for each example
        batch_size: batch size for DataLoader
        samples: optional limit on number of examples to sample
        seed: optional random seed for reproducible sampling

    Returns:
        DataLoader yielding batches of token IDs of shape [batch_size, seq_len]
    """
    class IndexDataset(Dataset):
        def __init__(self, tensors):
            self.tensors = tensors

        def __getitem__(self, index):
            return self.tensors[index]

        def __len__(self):
            return len(self.tensors)

    def process_data(samples, tokenizer, seq_len, field_name):
        # concatenate texts, tokenize, and split into fixed subsequences
        test_ids = tokenizer("\n\n".join(samples[field_name]), return_tensors='pt').input_ids[0]
        test_ids_batch = []
        nsamples = test_ids.numel() // seq_len

        for i in range(nsamples):
            batch = test_ids[(i * seq_len):((i + 1) * seq_len)]
            test_ids_batch.append(batch)
        test_ids_batch = torch.stack(test_ids_batch)
        return IndexDataset(tensors=test_ids_batch)

    # Load the requested dataset split
    if "wikitext" in dataset_name.lower():
        test_data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
        test_dataset = process_data(test_data, tokenizer, seq_len, 'text')
    elif "ptb" in dataset_name.lower():
        test_data = load_dataset('ptb_text_only', 'penn_treebank', split='test', trust_remote_code=True)
        
        # Fix 1: Remove <unk> artifacts from PTB's restricted-vocabulary preprocessing
        sentences = [s.replace('<unk>', '') for s in test_data['sentence']]
        
        # Fix 2: Join with a single space, not "\n\n" (matches standard eval protocol)
        test_ids = tokenizer("\n\n".join(sentences), return_tensors='pt').input_ids[0]
        
        test_ids_batch = []
        nsamples = test_ids.numel() // seq_len
        for i in range(nsamples):
            batch = test_ids[(i * seq_len):((i + 1) * seq_len)]
            test_ids_batch.append(batch)
        test_ids_batch = torch.stack(test_ids_batch)
        test_dataset = IndexDataset(tensors=test_ids_batch)
        
    elif "c4" in dataset_name.lower():
        test_data = load_dataset('json', data_files="datasets/c4-validation.00000-of-00008.json.gz")["train"]
        test_dataset = process_data(test_data[0:2000], tokenizer, seq_len, 'text')
        
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return test_loader

import math

def resolve_dynamic_rank(name, in_features, out_features, dynamic_ranks, default_ratio, seqlen=2048, fallback_type='standard'):
    """
    Try to obtain a low-rank value for `name` from a dictionary of dynamic ranks.
    Matching strategy:
      1) exact key match
      2) suffix match (json_key endswith name) to be robust to prefixes
      3) fallback to get_truncate(in_features, out_features, default_ratio)
      
    Ensures rank is at least 1 and <= min(in_features, out_features).
    """
    max_rank = min(in_features, out_features)
    rank = None
    
    if dynamic_ranks is None:
        dynamic_ranks = {}

    def calc_rank_from_gamma(gamma):
        m, n = out_features, in_features
        cut = min(n, m) / seqlen
        if cut > 1:
            return min(m, n, max(1, cut * math.ceil(gamma)))
        else:
            return min(m, n, max(1, math.ceil(gamma)))
        
    # Check if the dict is dobi-style (contains gamma values floats) or direct rank values (integers), 
    # if it's dobi-style, we need to convert gamma to rank using the formula derived from the paper's method section. 
    # If it's direct rank values, we can use them as is (after ensuring they are integers and within bounds).

    def parse_dynamic_val(val):
        if isinstance(val, float) or (isinstance(val, str) and '.' in str(val)):
            return calc_rank_from_gamma(float(val))
        else:
            return int(val)

    # Exact match
    if name in dynamic_ranks and dynamic_ranks[name] is not None:
        rank = parse_dynamic_val(dynamic_ranks[name])
    else:
        # Try suffix matches (prefer the shortest matching suffix)
        for k, v in dynamic_ranks.items():
            if v is None:
                continue
            if k.endswith(name) or name.endswith(k):
                rank = parse_dynamic_val(v)
                break

    if rank is None:
        # Fallback to existing heuristic
        if fallback_type == 'dobi':
            rank = get_dobi_truncate(in_features, out_features, default_ratio)
        else:
            rank = get_truncate(in_features, out_features, default_ratio)
        
    # Sanitize and bound check
    try:
        rank = int(rank)
    except Exception:
        if fallback_type == 'dobi':
            rank = int(get_dobi_truncate(in_features, out_features, default_ratio))
        else:
            rank = int(get_truncate(in_features, out_features, default_ratio))
        
    rank = max(1, min(rank, max_rank))
    return rank

def get_truncate(in_features, out_features, ratio, rank_step=32):
    ratio = round(in_features * out_features * ratio / (in_features + out_features)) + (rank_step//2)
    return ratio// rank_step * rank_step

def get_dobi_truncate(in_features, out_features, ratio, rank_step=32):
    k = ratio * min(in_features, out_features)
    k = max(1, int(k))
    return k // rank_step * rank_step if k >= rank_step else k

def get_unique_path(path: str) -> str:
    base, ext = os.path.splitext(path)
    counter = 1
    new_path = path
    while os.path.exists(new_path):
        counter += 1
        new_path = f"{base}_{counter}{ext}"
    return new_path

def predict_rank(layer_idx, proj_type, base_rank, total_layers=32):
    """
    Predicts the heuristic rank for a specific matrix layer and type.
    
    Args:
        layer_idx (int): The current layer index (e.g., 0 to 31).
        proj_type (str): The projection type (e.g., 'q_proj', 'v_proj').
        base_rank (int): The uniform baseline rank for this target ratio.
        total_layers (int): The total number of layers in the model.
        
    Returns:
        int: The heuristically predicted low rank.
    """
    
    # 1. Base Multipliers (Derived from the Bar Chart Averages)
    base_multipliers = {
    "q_proj": 0.6665122122936266,
    "k_proj": 0.6020142083864071,
    "v_proj": 1.3964435284633836,
    "o_proj": 0.770997718350368,
    "gate_proj": 1.0639712570728022,
    "up_proj": 1.155618415370818,
    "down_proj": 1.344442660062595
}
    
    # Default to 1.0 (uniform) if projection type is unknown
    base_scalar = base_multipliers.get(proj_type, 1.0)
    
    # 2. Depth Modulation (Derived from the Line Chart trends)
    # Normalize depth to range [-1, 1] to easily center parabolas at the middle layer
    normalized_depth = (layer_idx - (total_layers / 2)) / (total_layers / 2)
    depth_modifier = 1.0 
    
    if proj_type == 'v_proj':
        # Inverted U-shape: Penalize the edges, boost the middle layers
        # Example empirical fit: y = 1.0 - 0.3 * x^2
        depth_modifier = 1.0 - 0.3 * (normalized_depth ** 2)
        
    elif proj_type == 'o_proj':
        # U-shape: Boost the edges (relative to average), heavily penalize the middle
        # Example empirical fit: y = 1.0 + 0.5 * x^2
        depth_modifier = 1.0 + 0.5 * (normalized_depth ** 2)

    # 3. Calculate Final Rank
    heuristic_rank = int(base_rank * base_scalar * depth_modifier)
    
    # Ensure rank is at least 1
    return max(1, heuristic_rank)
