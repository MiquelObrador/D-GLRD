#!/usr/bin/env python
"""Per-layer deviation from the dense teacher, TinyLlama r0.6 ablation models (Noisy/Clean variants).
Held-out data: the first --nseq non-overlapping --seqlen-token chunks of WikiText-2 VALIDATION (not used for
calibration nor for the paper's test perplexity). Everything in fp32, one sequence at a time, on --device.
For each decoder layer l (raw output of the layer, captured with forward hooks), accumulated over all tokens:
  rel_err[l]  = sqrt( sum ||h_s - h_t||^2 / sum ||h_t||^2 )        (relative Frobenius error)
  cos[l]      = mean over tokens of cos(h_s, h_t)
Final output: kl = mean over tokens of KL(p_teacher || p_student) of the next-token distributions, and the
perplexity of teacher and student on the same chunks (float64 NLL sum).
Model spec lines: name|path            -> compressed model (SVDModel.load_model)
                  name|svdinit:<path>  -> plain truncated SVD (D-GLRD init, sqrt(S) split) at the ranks of <path>
"""
import argparse, json, math, os, re, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--code-root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
p.add_argument("--model-base", default="TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T")
p.add_argument("--models", required=True)
p.add_argument("--nseq", type=int, default=32)
p.add_argument("--seqlen", type=int, default=2048)
p.add_argument("--device", default="cuda")
p.add_argument("--out", required=True)
a = p.parse_args()
sys.path.insert(0, a.code_root)
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from modules.svdmodels import SVDModel
from modules.modules import SVDLinearLayer
dev = a.device

tok = AutoTokenizer.from_pretrained(a.model_base)
ids = tok("\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")["text"]), return_tensors="pt").input_ids[0]
n = min(a.nseq, len(ids) // a.seqlen)
data = [ids[i * a.seqlen:(i + 1) * a.seqlen].unsqueeze(0) for i in range(n)]

def capture(model):
    outs, hs = {}, []
    for i, layer in enumerate(model.model.layers):
        hs.append(layer.register_forward_hook(lambda m, inp, out, i=i: outs.__setitem__(i, (out[0] if isinstance(out, tuple) else out).detach())))
    return outs, hs

teacher = AutoModelForCausalLM.from_pretrained(a.model_base, torch_dtype=torch.float32).eval().to(dev)
t_outs, _ = capture(teacher)
L = len(teacher.model.layers)
res = {"_meta": {"args": vars(a), "nseq": n, "ntokens_per_seq": a.seqlen, "n_layers": L}}

def build(spec):
    base = AutoModelForCausalLM.from_pretrained(a.model_base, torch_dtype=torch.float32)
    if spec.startswith("svdinit:"):
        sd = torch.load(spec[8:], map_location="cpu")
        sd = sd.get("model_state_dict", sd) if isinstance(sd, dict) else sd
        for name, mod in list(base.named_modules()):
            key = f"{name}.u_linear.weight"
            if not isinstance(mod, nn.Linear) or key not in sd: continue
            k = sd[key].shape[1]; W = mod.weight.data.to(dev)
            U, S, VT = torch.linalg.svd(W, full_matrices=False); s = torch.diag(torch.sqrt(S))
            new = SVDLinearLayer(vt_parameter=(s[:k, :k] @ VT[:k, :]).cpu(), u_parameter=(U[:, :k] @ s[:k, :k]).cpu(),
                                 bias=None if mod.bias is None else mod.bias.data.clone())
            setattr(base.get_submodule(name.rsplit(".", 1)[0]), name.rsplit(".", 1)[1], new)
        return base
    ratio = float(re.search(r"_r(\d+\.\d+)", os.path.basename(spec)).group(1))
    return SVDModel.load_model(model=base, ratio=ratio, model_path=spec, SEQLEN=a.seqlen)

for line in open(a.models):
    line = line.strip()
    if not line or line.startswith("#"): continue
    name, spec = line.split("|"); t0 = time.time()
    st = build(spec).float().eval().to(dev); s_outs, _ = capture(st)
    num = [0.0] * L; den = [0.0] * L; cos = [0.0] * L; kl = 0.0; nll_t = 0.0; nll_s = 0.0; ntok = 0
    with torch.no_grad():
        for x in data:
            x = x.to(dev)
            lt = teacher(input_ids=x, use_cache=False).logits.float()
            ls = st(input_ids=x, use_cache=False).logits.float()
            for l in range(L):
                ht, hs_ = t_outs[l][0].double(), s_outs[l][0].double()
                num[l] += (hs_ - ht).pow(2).sum().item(); den[l] += ht.pow(2).sum().item()
                cos[l] += F.cosine_similarity(hs_, ht, dim=-1).sum().item()
            lpt, lps = F.log_softmax(lt[0], -1), F.log_softmax(ls[0], -1)
            kl += (lpt.exp() * (lpt - lps)).sum().double().item()
            tgt = x[0, 1:]
            nll_t += -lpt[:-1].gather(1, tgt[:, None]).double().sum().item()
            nll_s += -lps[:-1].gather(1, tgt[:, None]).double().sum().item()
            ntok += x.shape[1]
    res[name] = {"spec": spec, "rel_err": [math.sqrt(u / v) for u, v in zip(num, den)],
                 "cos": [c / ntok for c in cos], "kl_final": kl / ntok,
                 "ppl_teacher": math.exp(nll_t / (ntok - n)), "ppl_student": math.exp(nll_s / (ntok - n)),
                 "time_s": time.time() - t0}
    print(name, "rel_err last", res[name]["rel_err"][-1], "kl", res[name]["kl_final"], "ppl", res[name]["ppl_student"], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    del st; torch.cuda.empty_cache() if dev.startswith("cuda") else None
print("done", a.out)
