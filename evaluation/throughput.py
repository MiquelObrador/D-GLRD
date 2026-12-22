#!/usr/bin/env python
"""Inference speed of the REAL compressed checkpoints vs the dense model, LLaMA-7B, bf16, RTX 4090.
For each model and batch size B (incl. B=1, the workstation case):
  prefill_ms      : one forward pass over a (B, prompt_len) prompt with KV cache (= time to first token)
  generate_s      : model.generate(..., max_new_tokens=G, min_new_tokens=G, greedy, KV cache) for G new tokens
  decode_ms_tok   : (generate_s - prefill_s) / (G - 1)      (per-step latency after the first token)
  gen_tok_s       : B * G / generate_s                       (generated tokens per second)
Median over --reps timed repetitions after --warmup untimed ones; torch.cuda.synchronize around each.
Random token ids (fixed seed): speed does not depend on the content. OOM is recorded, not fatal.
Models list: lines name|loader|base|path (loader svd = SVDModel.load_model, dobi = load_dobi_model, dense).
"""
import argparse, json, os, re, statistics, sys, time
import torch

p = argparse.ArgumentParser()
p.add_argument("--code-root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
p.add_argument("--models", required=True)
p.add_argument("--batch-sizes", default="1,8,32")
p.add_argument("--prompt-len", type=int, default=128)
p.add_argument("--gen-len", type=int, default=128)
p.add_argument("--warmup", type=int, default=2)
p.add_argument("--reps", type=int, default=5)
p.add_argument("--out", required=True)
a = p.parse_args()
sys.path.insert(0, a.code_root)
from transformers import AutoModelForCausalLM

res = json.load(open(a.out)) if os.path.exists(a.out) else {}
res.setdefault("_meta", {})
res["_meta"].update(args=vars(a), gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                    transformers=__import__("transformers").__version__)
def dump(): json.dump(res, open(a.out, "w"), indent=1)

def timed(fn):
    torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); return time.perf_counter() - t

for line in open(a.models):
    line = line.strip()
    if not line or line.startswith("#"): continue
    name, loader, base, path = line.split("|")
    if name in res and res[name].get("done"): continue
    if path != "-" and not os.path.exists(path):
        res[name] = {"skipped": f"missing {path}"}; dump(); continue
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
    if loader != "dense":
        from modules.svdmodels import SVDModel
        ratio = float(re.search(r"_r(\d+\.\d+)", os.path.basename(path)).group(1))
        load = SVDModel.load_model if loader == "svd" else SVDModel.load_dobi_model
        model = load(model=model, ratio=ratio, model_path=path, SEQLEN=2048)
    model.bfloat16().eval().cuda()   # as evaluate.py
    R = {"loader": loader, "path": path, "n_params": sum(t.numel() for t in model.parameters()),
         "load_s": time.time() - t0, "bs": {}}
    g = torch.Generator().manual_seed(0)
    for B in [int(x) for x in a.batch_sizes.split(",")]:
        ids = torch.randint(100, model.config.vocab_size - 1, (B, a.prompt_len), generator=g).cuda()
        att = torch.ones_like(ids)
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                pre = lambda: model(input_ids=ids, attention_mask=att, use_cache=True)
                gen = lambda: model.generate(input_ids=ids, attention_mask=att, max_new_tokens=a.gen_len,
                                             min_new_tokens=a.gen_len, do_sample=False, use_cache=True, pad_token_id=0)
                for _ in range(a.warmup): pre(); gen()
                tp = [timed(pre) for _ in range(a.reps)]
                tg = [timed(gen) for _ in range(a.reps)]
            mp, mg = statistics.median(tp), statistics.median(tg)
            R["bs"][str(B)] = {"prefill_ms": 1e3 * mp, "generate_s": mg, "decode_ms_tok": 1e3 * (mg - mp) / (a.gen_len - 1),
                               "gen_tok_s": B * a.gen_len / mg, "prefill_tok_s": B * a.prompt_len / mp,
                               "prefill_all_s": tp, "generate_all_s": tg,
                               "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30}
        except torch.cuda.OutOfMemoryError:
            R["bs"][str(B)] = "OOM"
        print(name, B, R["bs"][str(B)] if R["bs"][str(B)] == "OOM" else
              {k: v for k, v in R["bs"][str(B)].items() if not k.endswith("_all_s")}, flush=True)
        res[name] = R; dump()
    R["done"] = True; res[name] = R; dump()
    del model; torch.cuda.empty_cache()
print("done", a.out)
