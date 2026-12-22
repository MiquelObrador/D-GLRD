#!/usr/bin/env python
"""LoRA on the low-rank FACTORS (u_linear / vt_linear of SVDLinearLayer) of a compressed LLaMA, merged back into
the factors, so the parameter count and the ranks of the compressed model do not change.

Used by
  (1) SVD-LLM parameter update. Official recipe, github.com/AIoT-MLSys-Lab/SVD-LLM @ 7538cca
      (README "Parameter Update with Sequential Low-rank Approximation" + utils/LoRA.py):
      stage 1 LoRA on U (u_linear), merge; stage 2 LoRA on V (vt_linear), merge.
      yahma/alpaca-cleaned, val 2000 (split seed 42), alpaca prompt, train_on_inputs False, cutoff 256,
      lora r 8, alpha 16, dropout 0.05, lr 1e-4, batch 64 (micro 4), 2 epochs (README), warmup 100,
      eval every 100 steps, checkpoint every 200 steps, best checkpoint (val loss) restored at the end.
  (2) End-to-end LoRA on D-GLRD's variable-rank factors. Init = D-GLRD's own init
      (plain SVD of W, sqrt(S) split, D_GLRD.py:347-353) at the paper ranks; data = D-GLRD's 256x2048
      WikiText-2 calibration set (utils.get_calib_train_data, same seed); one joint stage on U and V;
      early stopping on held-out WikiText-2 VALIDATION chunks (never the test split); wall-clock cap.

Reimplementation of the official recipe. Differences from the official SVD-LLM code:
  - bf16 autocast with fp32 LoRA weights and an fp32 master copy of the factors (official: model.half() + fp16);
  - own training loop that reproduces the HF Trainer defaults used there (torch AdamW, wd 0, eps 1e-8,
    linear schedule with warmup, grad-norm clip 1.0, loss/grad_accum); no peft dependency (same LoRA
    parametrisation as peft: A kaiming_uniform(a=sqrt(5)), B = 0, scale alpha/r);
  - the compressed model is ours (SVD-LLM (W) from svd_llm.py), not the official step 1.
Output: a state_dict .pt with the same keys as the input (loadable by SVDModel.load_model / evaluate.sh),
fp32, plus <out>.json with the training log (losses, best step, timings, peak VRAM).
"""
import argparse, copy, json, math, os, re, sys, time, random
import torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--code-root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
p.add_argument("--model-base", default="huggyllama/llama-7b")
p.add_argument("--model-path", default=None, help="compressed .pt (SVDLinearLayer state dict)")
p.add_argument("--init-ranks", default=None, help="rank JSON: build D-GLRD's init (plain SVD) at these ranks instead")
p.add_argument("--ratio", type=float, default=None, help="only for --init-ranks fallback / naming")
p.add_argument("--save-init", default=None, help="with --init-ranks: also save the init model here")
p.add_argument("--out", required=True, help="output .pt (must contain _r<ratio> for evaluate.py)")
p.add_argument("--stages", default="u,vt", help="'u,vt' = sequential (SVD-LLM); 'u+vt' = one joint stage")
p.add_argument("--data", choices=["alpaca", "calib"], default="alpaca")
p.add_argument("--lora-r", type=int, default=8)
p.add_argument("--lora-alpha", type=float, default=16)
p.add_argument("--lora-dropout", type=float, default=0.05)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--batch-size", type=int, default=64)
p.add_argument("--micro-batch", type=int, default=4)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--sched", choices=["linear", "cosine"], default="linear")
p.add_argument("--warmup-steps", type=int, default=100)
p.add_argument("--warmup-ratio", type=float, default=0.0, help="if >0 overrides --warmup-steps")
p.add_argument("--eval-every", type=int, default=100, help="optimizer steps; 0 = once per epoch")
p.add_argument("--save-every", type=int, default=200, help="best ckpt only considered at these steps (HF Trainer); 0 = every eval")
p.add_argument("--eval-batch", type=int, default=8)
p.add_argument("--patience", type=int, default=0, help="early stopping: evals without improvement; 0 = off")
p.add_argument("--max-hours", type=float, default=0, help="training wall-clock cap for ALL stages; 0 = off")
p.add_argument("--cutoff-len", type=int, default=256)
p.add_argument("--val-size", type=int, default=2000)
p.add_argument("--calib-samples", type=int, default=256)
p.add_argument("--seqlen", type=int, default=2048)
p.add_argument("--heldout-chunks", type=int, default=32)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--grad-ckpt", type=int, default=1)
p.add_argument("--max-steps", type=int, default=0, help="debug: cap optimizer steps per stage")
p.add_argument("--device", default="cuda")
a = p.parse_args()

sys.path.insert(0, a.code_root)
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from datasets import load_dataset
from modules.modules import SVDLinearLayer
from utils.utils import get_calib_train_data, resolve_dynamic_rank

dev = a.device; CUDA = dev.startswith("cuda")
random.seed(a.seed); torch.manual_seed(a.seed)
if CUDA: torch.cuda.manual_seed_all(a.seed)
LOG = {"args": vars(a), "stages": [], "timings_s": {}}
def dump():
    with open(re.sub(r"\.pt$", "", a.out) + ".json", "w") as f: json.dump(LOG, f, indent=1)
def now(): return time.time()
T0 = now()

# ---------------------------------------------------------------- model (fp32, CPU)
tok = AutoTokenizer.from_pretrained(a.model_base)
base = AutoModelForCausalLM.from_pretrained(a.model_base, torch_dtype=torch.float32)
if a.init_ranks:
    ranks = json.load(open(a.init_ranks)); used = {}
    for name, mod in list(base.named_modules()):
        if not isinstance(mod, nn.Linear) or name == "lm_head": continue
        W = mod.weight.data.to(dev, torch.float32); out_f, in_f = W.shape
        k = resolve_dynamic_rank(name, in_f, out_f, ranks, a.ratio, a.seqlen); used[name] = k
        U, S, VT = torch.linalg.svd(W, full_matrices=False)       # D_GLRD.py:347-353
        s = torch.diag(torch.sqrt(S))
        new = SVDLinearLayer(vt_parameter=(s[:k, :k] @ VT[:k, :]).cpu(), u_parameter=(U[:, :k] @ s[:k, :k]).cpu(),
                             bias=None if mod.bias is None else mod.bias.data.clone())
        parent = base.get_submodule(name.rsplit(".", 1)[0]); setattr(parent, name.rsplit(".", 1)[1], new)
        del W, U, S, VT
    model = base
    LOG["init_ranks_used"] = used; LOG["init_n_ranks"] = len(used)
    assert len(used) == len(ranks), f"{len(used)} linear layers vs {len(ranks)} ranks in JSON"
    for k_, v_ in used.items(): assert ranks[k_] == v_, (k_, ranks[k_], v_)
    if a.save_init:
        torch.save(model.state_dict(), a.save_init); LOG["init_saved"] = a.save_init
else:
    from modules.svdmodels import SVDModel
    ratio = float(re.search(r"_r(\d+\.\d+)", os.path.basename(a.model_path)).group(1))
    model = SVDModel.load_model(model=base, ratio=ratio, model_path=a.model_path, SEQLEN=a.seqlen)
model.float()
svd_mods = {n: m for n, m in model.named_modules() if isinstance(m, SVDLinearLayer)}
LOG["n_svd_modules"] = len(svd_mods); LOG["n_params"] = sum(t.numel() for t in model.parameters())
master = {k: v.detach().clone() for k, v in model.state_dict().items()}   # fp32 master copy (CPU)
model.to(torch.bfloat16 if CUDA else torch.float32).to(dev)   # CPU = smoke tests only, fp32
model.config.use_cache = False
for t in model.parameters(): t.requires_grad_(False)
if a.grad_ckpt: model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
LOG["timings_s"]["load"] = now() - T0; dump()

# ---------------------------------------------------------------- data
def pad_left(seqs, labels, mult=8):
    L = max(len(s) for s in seqs); L = ((L + mult - 1) // mult) * mult
    ids = torch.zeros(len(seqs), L, dtype=torch.long); lab = torch.full((len(seqs), L), -100, dtype=torch.long)
    att = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, labels)):
        ids[i, L - len(s):] = torch.tensor(s); lab[i, L - len(l):] = torch.tensor(l); att[i, L - len(s):] = 1
    return ids, att, lab

if a.data == "alpaca":
    tok.pad_token_id = 0; tok.padding_side = "left"
    T_IN = ("Below is an instruction that describes a task, paired with an input that provides further context. "
            "Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n")
    T_NO = ("Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"
            "### Instruction:\n{instruction}\n\n### Response:\n")
    def prompt(ins, inp, out=None):
        r = T_IN.format(instruction=ins, input=inp) if inp else T_NO.format(instruction=ins)
        return r + out if out else r
    def tokenize(text, add_eos=True):
        ids = tok(text, truncation=True, max_length=a.cutoff_len, padding=False)["input_ids"]
        if ids[-1] != tok.eos_token_id and len(ids) < a.cutoff_len and add_eos: ids = ids + [tok.eos_token_id]
        return ids
    def encode(d):   # utils/LoRA.py generate_and_tokenize_prompt, train_on_inputs=False, add_eos_token=False
        full = tokenize(prompt(d["instruction"], d["input"], d["output"]))
        ulen = len(tokenize(prompt(d["instruction"], d["input"]), add_eos=False))
        return full, [-100] * ulen + full[ulen:]
    ds = load_dataset("yahma/alpaca-cleaned")["train"].train_test_split(test_size=a.val_size, shuffle=True, seed=42)
    train = [encode(d) for d in ds["train"]]; val = [encode(d) for d in ds["test"]]
    def train_batches(epoch):
        g = torch.Generator().manual_seed(a.seed + epoch); perm = torch.randperm(len(train), generator=g).tolist()
        for i in range(0, len(perm) - a.micro_batch + 1, a.micro_batch):
            yield pad_left([train[j][0] for j in perm[i:i + a.micro_batch]], [train[j][1] for j in perm[i:i + a.micro_batch]])
    def val_batches():
        for i in range(0, len(val), a.eval_batch):
            yield pad_left([v[0] for v in val[i:i + a.eval_batch]], [v[1] for v in val[i:i + a.eval_batch]])
    n_train = len(train)
else:
    dl = get_calib_train_data("wikitext2", tok, a.calib_samples, seqlen=a.seqlen, seed=a.seed, batch_size=1)
    calib = torch.cat([b["input_ids"] for b in dl], 0)                    # (256, 2048), identical to D-GLRD's
    vt = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")["text"])
    vids = tok(vt, return_tensors="pt").input_ids[0]
    held = torch.stack([vids[i * a.seqlen:(i + 1) * a.seqlen] for i in range(min(a.heldout_chunks, len(vids) // a.seqlen))])
    LOG["calib_shape"] = list(calib.shape); LOG["heldout_shape"] = list(held.shape)
    def train_batches(epoch):
        g = torch.Generator().manual_seed(a.seed + epoch); perm = torch.randperm(len(calib), generator=g)
        for i in range(0, len(perm) - a.micro_batch + 1, a.micro_batch):
            x = calib[perm[i:i + a.micro_batch]]; yield x, torch.ones_like(x), x.clone()
    def val_batches():
        for i in range(0, len(held), a.eval_batch):
            x = held[i:i + a.eval_batch]; yield x, torch.ones_like(x), x.clone()
    n_train = len(calib)
LOG["n_train"] = n_train; LOG["timings_s"]["data"] = now() - T0 - LOG["timings_s"]["load"]; dump()

# ---------------------------------------------------------------- LoRA
class LoRA(nn.Module):
    def __init__(self, base_lin, r, alpha, dropout):
        super().__init__()
        self.base = base_lin; self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, base_lin.in_features, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base_lin.out_features, r, device=dev, dtype=torch.float32))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(self.drop(x), self.A.to(x.dtype)), self.B.to(x.dtype))

@torch.no_grad()
def evaluate():
    model.eval(); tot, n = 0.0, 0
    for ids, att, lab in val_batches():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=CUDA):
            out = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev))
        tot += out.loss.float().item() * ids.shape[0]; n += ids.shape[0]
    model.train(); return tot / n

deadline = T0 + a.max_hours * 3600 if a.max_hours > 0 else None
if CUDA: torch.cuda.reset_peak_memory_stats()
for stage in a.stages.split(","):
    parts = stage.split("+"); ts = now(); S = {"stage": stage, "evals": [], "train_loss": []}
    wrapped = []
    for n_, m in svd_mods.items():
        for part in parts:
            attr = {"u": "u_linear", "vt": "vt_linear"}[part]
            w = LoRA(getattr(m, attr), a.lora_r, a.lora_alpha, a.lora_dropout); setattr(m, attr, w)
            wrapped.append((f"{n_}.{attr}", m, attr, w))
    params = [t for _, _, _, w in wrapped for t in (w.A, w.B)]
    S["trainable_params"] = sum(t.numel() for t in params)
    accum = a.batch_size // a.micro_batch
    steps_per_epoch = max((n_train // a.micro_batch) // accum, 1)
    total = steps_per_epoch * a.epochs if not a.max_steps else min(a.max_steps, steps_per_epoch * a.epochs)
    warm = int(math.ceil(a.warmup_ratio * total)) if a.warmup_ratio > 0 else a.warmup_steps
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    sch = (get_linear_schedule_with_warmup if a.sched == "linear" else get_cosine_schedule_with_warmup)(opt, warm, total)
    eval_every = a.eval_every if a.eval_every > 0 else steps_per_epoch
    save_every = a.save_every if a.save_every > 0 else eval_every
    S.update(steps_per_epoch=steps_per_epoch, total_steps=total, warmup=warm, accum=accum)
    v0 = evaluate(); S["evals"].append({"step": 0, "val_loss": v0}); print(f"[{stage}] step 0 val {v0:.5f}", flush=True)
    # step 0 (no LoRA) is a candidate: if no checkpoint beats it, nothing is merged
    best, best_step, best_state, bad, step, stop = v0, 0, None, 0, 0, None
    model.train()
    for ep in range(a.epochs):
        k, run = 0, 0.0
        for ids, att, lab in train_batches(ep):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=CUDA):
                loss = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev)).loss / accum
            loss.backward(); run += loss.item(); k += 1
            if k % accum: continue
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            step += 1; S["train_loss"].append([step, run]); run = 0.0
            if step % eval_every == 0 or step == total:
                vl = evaluate(); S["evals"].append({"step": step, "val_loss": vl, "t": now() - ts})
                if (step % save_every == 0 or step == total) and vl < best:
                    best, best_step, bad = vl, step, 0
                    best_state = [(w.A.detach().clone(), w.B.detach().clone()) for *_, w in wrapped]
                elif a.patience:
                    bad += 1
                print(f"[{stage}] step {step}/{total} val {vl:.5f} best {best:.5f}@{best_step}", flush=True); dump()
                if a.patience and bad >= a.patience: stop = "early_stopping"
            if deadline and now() > deadline: stop = "max_hours"
            if step >= total or stop: break
        if step >= total or stop: break
    S.update(best_val_loss=best, best_step=best_step, merged=best_state is not None, steps_done=step, stopped=stop or "completed", train_s=now() - ts)
    # merge the best LoRA into the fp32 master factors, then put the (bf16) merged factors back
    with torch.no_grad():
        for i, (key, m, attr, w) in enumerate(wrapped):
            wk = key + ".weight"
            if best_state is not None:
                A_, B_ = best_state[i]; master[wk] = master[wk] + (w.scale * (B_.float() @ A_.float())).cpu()
            setattr(m, attr, w.base); w.base.weight.data.copy_(master[wk].to(w.base.weight.dtype))
    del opt, params, wrapped, best_state
    if CUDA: torch.cuda.empty_cache()
    LOG["stages"].append(S); dump()
    if stop == "max_hours": break

LOG["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 2**30 if CUDA else None
assert sum(v.numel() for v in master.values()) == sum(v.numel() for v in model.state_dict().values())
torch.save(master, a.out)
LOG["timings_s"]["total"] = now() - T0; dump()
print("saved", a.out)
