"""Full float32 perplexity (WikiText-2 / C4 / PTB) of a saved model, without recalibration.

Weights, activations, logits and
cross-entropy in float32, NLL accumulated in float64, ppl = exp(sum NLL / n tokens).
Data: utils.load_eval_tokenized_dataset(seq_len, batch_size=1), as evaluate.py.

Loaders (--loader):
  svd   : SVDModel.load_model      (D-GLRD, uniform GLRD, SVD-LLM, TinyLlama ablations)
  dobi  : SVDModel.load_dobi_model (D-GLRD*, 8-bit remapping)
  dense : the uncompressed Hugging Face model
Execution (--mode):
  full      : whole fp32 model on the GPU (every compressed LLaMA-7B fits in 24 GB)
  layerwise : fp32 model on the CPU; one decoder layer at a time is moved to the GPU and applied to all
              sequences, whose hidden states are kept on the CPU. Same arithmetic, less VRAM
              (dense 7B, LLaMA-13B).
  auto      : full, and layerwise if full runs out of memory.
Run with cwd anywhere; --code-root must hold modules/, utils/ and datasets/.
Writes only --out (JSON, updated after each dataset).
"""
import argparse, json, os, re, sys, time
import torch, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--code-root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
p.add_argument("--model-base", default="huggyllama/llama-7b")
p.add_argument("--model-path", default=None, help="not needed for --loader dense")
p.add_argument("--loader", choices=["svd", "dobi", "dense"], default="svd")
p.add_argument("--mode", choices=["full", "layerwise", "auto"], default="auto")
p.add_argument("--datasets", default="wikitext2,c4,ptb")
p.add_argument("--seq-len", type=int, default=2048)
p.add_argument("--device", default="cuda:0")
p.add_argument("--max-batches", type=int, default=0, help="testing only: limit sequences per dataset")
p.add_argument("--out", required=True)
a = p.parse_args()

sys.path.insert(0, a.code_root)
os.chdir(a.code_root)
os.environ["HF_DATASETS_TRUST_REMOTE_CODE"] = "1"
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils.utils import load_eval_tokenized_dataset

torch.manual_seed(42)
dev = torch.device(a.device)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
res = {"protocol": "full fp32 (weights, activations, logits, CE), float64 NLL accumulation",
       "model_path": a.model_path, "model_base": a.model_base, "loader": a.loader, "seq_len": a.seq_len,
       "torch": torch.__version__, "device": str(dev),
       "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
       "max_batches": a.max_batches, "results": {}, "mode_used": {}, "timings_s": {}}

def dump():
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)

t0 = time.time()
base = AutoModelForCausalLM.from_pretrained(a.model_base, torch_dtype=torch.bfloat16)
if a.loader == "dense":
    model = base
else:
    from modules.svdmodels import SVDModel
    m = re.search(r"_r(\d+\.\d+)", os.path.basename(a.model_path))
    ratio = float(m.group(1))
    load = SVDModel.load_model if a.loader == "svd" else SVDModel.load_dobi_model
    model = load(model=base, ratio=ratio, model_path=a.model_path, SEQLEN=a.seq_len)
model.float().eval()  # on the CPU
tok = AutoTokenizer.from_pretrained(a.model_base)
res["n_params"] = sum(p_.numel() for p_ in model.parameters())
res["timings_s"]["load"] = time.time() - t0
dump()

def batches(ds):
    out = []
    for i, b in enumerate(load_eval_tokenized_dataset(tokenizer=tok, dataset_name=ds, seq_len=a.seq_len, batch_size=1)):
        if a.max_batches and i >= a.max_batches:
            break
        out.append(b)
    return out

def nll(logits, b):
    labels = b[:, 1:].reshape(-1).to(logits.device)
    l = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(), labels, reduction="none")
    return l.double().sum().item(), l.numel()

@torch.no_grad()
def run_full(bs):
    model.to(dev)
    s, n = 0.0, 0
    for b in bs:
        ds_, dn = nll(model(input_ids=b.to(dev), use_cache=False).logits, b)
        s += ds_; n += dn
    return s, n

@torch.no_grad()
def run_layerwise(bs):
    model.to("cpu"); torch.cuda.empty_cache()
    m = model.model
    m.embed_tokens.to(dev); m.rotary_emb.to(dev)
    hs = [m.embed_tokens(b.to(dev)).cpu() for b in bs]
    m.embed_tokens.to("cpu")
    for layer in m.layers:
        layer.to(dev)
        for i, h in enumerate(hs):
            x = h.to(dev)
            pos = torch.arange(x.shape[1], device=dev).unsqueeze(0)
            pe = m.rotary_emb(x, pos)
            hs[i] = layer(x, attention_mask=None, position_ids=pos, position_embeddings=pe)[0].cpu()
        layer.to("cpu")
    m.norm.to(dev); model.lm_head.to(dev)
    s, n = 0.0, 0
    for h, b in zip(hs, bs):
        ds_, dn = nll(model.lm_head(m.norm(h.to(dev))), b)
        s += ds_; n += dn
    m.norm.to("cpu"); model.lm_head.to("cpu"); m.rotary_emb.to("cpu")
    return s, n

for ds in a.datasets.split(","):
    t = time.time()
    bs = batches(ds)
    mode = a.mode
    if dev.type == "cpu" and mode == "auto":
        mode = "full"
    if mode in ("full", "auto"):
        try:
            s, n = run_full(bs); used = "full"
        except torch.cuda.OutOfMemoryError:
            if mode == "full":
                raise
            model.to("cpu"); torch.cuda.empty_cache()
            s, n = run_layerwise(bs); used = "layerwise (full OOM)"
    else:
        s, n = run_layerwise(bs); used = "layerwise"
    res["results"][ds] = {"ppl_fp32": float(torch.exp(torch.tensor(s / n, dtype=torch.float64))), "ntokens": n,
                          "nseq": len(bs)}
    res["mode_used"][ds] = used
    res["timings_s"][ds] = time.time() - t
    if dev.type == "cuda":
        res["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 2**30
    print(ds, res["results"][ds], used, f"{time.time()-t:.0f}s", flush=True)
    dump()

res["timings_s"]["total"] = time.time() - t0
dump()
print("DONE", json.dumps(res["results"]))
