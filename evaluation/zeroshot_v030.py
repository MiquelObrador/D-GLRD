#!/usr/bin/env python3
"""Zero-shot accuracy with lm-evaluation-harness v0.3.0, the version that reproduces the dense and SVD-LLM rows of the
cited baselines (comparison tables of the paper).

Needs a separate environment with lm-eval==0.3.0. Prompts, metrics ("acc", 0-shot) and task code are those of v0.3.0;
only the data sources of ARC and PIQA are remapped to parquet copies of the same data.
Usage: python evaluation/zeroshot_v030.py --loader dense|svd|dobi --model-base huggyllama/llama-7b
       [--model-path X.pt] --no-ptb --out results.json
"""
import argparse, json, os, re, sys, time
import torch, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--code-root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
p.add_argument("--model-base", default="huggyllama/llama-7b")
p.add_argument("--model-path", default=None)
p.add_argument("--loader", choices=["svd", "dobi", "dense"], default="svd")
p.add_argument("--tasks", default="openbookqa,arc_easy,arc_challenge,winogrande,hellaswag,piqa,mathqa")
p.add_argument("--batch-size", type=int, default=8)
p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
p.add_argument("--no-ptb", action="store_true")
p.add_argument("--ptb-variants", default="test_nn,test_sp,val_sp,test_nn_nounk")
p.add_argument("--skip-zeroshot", action="store_true")
p.add_argument("--ptb-dtype", choices=["bf16", "fp16", "fp32"], default="fp32", help="dense 7B does not fit in fp32 on 24 GB: use bf16 there")
p.add_argument("--limit", type=int, default=None, help="testing only")
p.add_argument("--device", default="cuda:0")
p.add_argument("--out", required=True)
a = p.parse_args()

sys.path.insert(0, a.code_root); os.chdir(a.code_root)
os.environ["HF_DATASETS_TRUST_REMOTE_CODE"] = "1"
import lm_eval
from lm_eval import tasks as lm_tasks, evaluator
from lm_eval.base import BaseLM
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

assert lm_eval.__version__ if hasattr(lm_eval, "__version__") else True
DT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.dtype]
dev = torch.device(a.device)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
import importlib.metadata as md
res = {"protocol": "cited-row protocol: lm-eval 0.3.0 zero-shot acc + SVD-LLM PTB loader (fp32)",
       "lm_eval_version": md.version("lm_eval"), "model_path": a.model_path, "model_base": a.model_base,
       "loader": a.loader, "dtype_zeroshot": a.dtype, "limit": a.limit, "results": {}, "timings_s": {}}
def dump():
    json.dump(res, open(a.out, "w"), indent=2)

t0 = time.time()
base = AutoModelForCausalLM.from_pretrained(a.model_base, torch_dtype=torch.bfloat16)
if a.loader == "dense":
    model = base
else:
    from modules.svdmodels import SVDModel
    ratio = float(re.search(r"_r(\d+\.\d+)", os.path.basename(a.model_path)).group(1))
    load = SVDModel.load_model if a.loader == "svd" else SVDModel.load_dobi_model
    model = load(model=base, ratio=ratio, model_path=a.model_path, SEQLEN=2048)
model.eval()
tok = AutoTokenizer.from_pretrained(a.model_base)
res["n_params"] = sum(x.numel() for x in model.parameters()); res["timings_s"]["load"] = time.time() - t0; dump()

# ---------------- PTB perplexity variants (which one the cited rows used is identified on the dense model) ----------------
# test_nn : SVD-LLM get_test_data (test split, "\n\n".join, <unk> kept)
# test_sp : test split, " ".join (GPTQ-style joining)
# val_sp  : validation split, " ".join (GPTQ datautils get_ptb uses the validation split)
# test_nn_nounk : test split, "\n\n".join, <unk> removed (= our evaluate.py protocol, sanity check)
def ptb_ids(variant):
    split = "validation" if variant.startswith("val") else "test"
    sents = load_dataset("ptb_text_only", "penn_treebank", split=split)["sentence"]
    if variant.endswith("nounk"): sents = [x.replace("<unk>", "") for x in sents]
    sep = " " if "_sp" in variant else "\n\n"
    return tok(sep.join(sents), return_tensors="pt").input_ids[0]
if not a.no_ptb:
    model.to(device=dev, dtype={"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.ptb_dtype])
    res["results"]["ptb"] = {}
    for variant in a.ptb_variants.split(","):
        t = time.time(); ids = ptb_ids(variant); n = ids.numel() // 2048
        nll, cnt = 0.0, 0
        with torch.no_grad():
            for i in range(n if a.limit is None else min(n, a.limit)):
                b = ids[i * 2048:(i + 1) * 2048].unsqueeze(0).to(dev)
                lg = model(b, use_cache=False).logits[:, :-1].float()
                nll += F.cross_entropy(lg.reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1), reduction="sum").double().item()
                cnt += b.size(1) - 1
        res["results"]["ptb"][variant] = {"dtype": a.ptb_dtype, "ppl": float(torch.exp(torch.tensor(nll / cnt))), "nseq": n, "ntokens": cnt, "s": time.time() - t}
        dump(); print("PTB", variant, res["results"]["ptb"][variant], flush=True)
if a.skip_zeroshot:
    sys.exit(0)

# ---------------- zero-shot, lm-eval 0.3.0 ----------------
model.to(dtype=DT, device=dev)

class Wrapped(BaseLM):
    def __init__(self, m, t, bs):
        super().__init__(); self.m, self.t, self.bs = m, t, bs
    @property
    def eot_token_id(self): return self.t.eos_token_id
    @property
    def max_length(self): return self.m.config.max_position_embeddings
    @property
    def max_gen_toks(self): return 256
    @property
    def batch_size(self): return self.bs
    @property
    def device(self): return dev
    def tok_encode(self, s): return self.t.encode(s, add_special_tokens=False)
    def tok_decode(self, x): return self.t.decode(x)
    def _model_call(self, inps):
        with torch.no_grad():
            return self.m(inps, use_cache=False).logits.float()
    def _model_generate(self, context, max_length, eos_token_id):
        return self.m.generate(context, max_length=max_length, eos_token_id=eos_token_id, do_sample=False)

REMAP = {"ai2_arc": "allenai/ai2_arc", "piqa": "baber/piqa"}
names = a.tasks.split(",")
tdict = {}
for nm in names:
    cls = lm_tasks.TASK_REGISTRY[nm]
    if getattr(cls, "DATASET_PATH", None) in REMAP:
        cls = type(cls.__name__, (cls,), {"DATASET_PATH": REMAP[cls.DATASET_PATH]})
    tdict[nm] = cls()
t = time.time()
out = evaluator.evaluate(lm=Wrapped(model, tok, a.batch_size), task_dict=tdict, num_fewshot=0, limit=a.limit)
res["timings_s"]["zeroshot"] = time.time() - t
res["results"]["zeroshot"] = out["results"]; res["versions"] = out.get("versions")
accs = [out["results"][n]["acc"] for n in names]
res["results"]["avg_acc"] = sum(accs) / len(accs)
dump()
print({n: round(out["results"][n]["acc"], 4) for n in names}, "avg", res["results"]["avg_acc"], flush=True)
