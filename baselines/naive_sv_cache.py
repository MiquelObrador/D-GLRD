#!/usr/bin/env python3
"""Naive-Allocation ablation (ZCA necessity table of the appendix).
Writes a rank_allocator.py --whitening-cache file whose singular values are those of the RAW weights W
(no activation scaling), keeping the layer names / shapes / total params of the activation-scaled cache.
rank_allocator.py then runs its unchanged SLSQP allocation on these spectra.
usage: naive_sv_cache.py --ref-cache llama7b-whitened_s42_n128.pt --model huggyllama/llama-7b --out naive.pt"""
import argparse, torch
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument('--ref-cache', required=True)
ap.add_argument('--model', default='huggyllama/llama-7b')
ap.add_argument('--out', required=True)
a = ap.parse_args()

ref = torch.load(a.ref_cache, map_location='cpu')
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
mods = dict(model.named_modules())
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
sv = {}
for name, meta in ref['layer_metadata'].items():
    W = mods[name].weight.data.float().to(dev)          # same cast as rank_allocator.py
    assert tuple(W.shape) == (meta['out_f'], meta['in_f']), name
    sv[name] = torch.linalg.svdvals(W).cpu()
    assert sv[name].shape == ref['singular_values_dict'][name].shape, name
    del W
torch.save({'layer_metadata': ref['layer_metadata'], 'singular_values_dict': sv,
            'total_original_params': ref['total_original_params'],
            'note': 'raw-weight singular values (naive allocation), built by naive_sv_cache.py'}, a.out)
print(f'{len(sv)} matrices written to {a.out}')
