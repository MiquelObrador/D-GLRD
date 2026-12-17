"""Held-out validation perplexity for model selection (e.g. choosing h_target) without touching evaluation data.

The validation set consists of `--n-heldout` sequences of `--seqlen` tokens drawn from the WikiText-2 *train*
split, guaranteed to be disjoint (at the character level) from the calibration sequences that
`utils.get_calib_train_data` draws for the given calibration seed and sample count. None of the reported
evaluation data (WikiText-2 test, PTB, C4 validation, lm-eval tasks) is used.

Usage:
  # 1) build the held-out set once (CPU only)
  python evaluate_heldout.py --build-only --heldout-file heldout_wikitext2.pt
  # 2) evaluate a compressed model on it (full float32)
  python evaluate_heldout.py --heldout-file heldout_wikitext2.pt --model-path results/model.pt --out res.json
"""
import argparse, json, os, random, re, time

import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--model-base", default="huggyllama/llama-7b")
p.add_argument("--model-path", default=None, help="Compressed .pt (D-GLRD state dict). Omit with --build-only.")
p.add_argument("--heldout-file", required=True, help="Where the held-out token ids are saved / loaded from")
p.add_argument("--build-only", action="store_true")
p.add_argument("--seqlen", type=int, default=2048)
p.add_argument("--calib-samples", type=int, default=256)
p.add_argument("--calib-seed", type=int, default=42)
p.add_argument("--n-heldout", type=int, default=64)
p.add_argument("--heldout-seed", type=int, default=1234)
p.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
p.add_argument("--out", default=None)
a = p.parse_args()

from transformers import AutoTokenizer, AutoModelForCausalLM


def calib_spans(text, tok, nsamples, seqlen, seed):
    """Replicates utils.get_calib_train_data exactly and returns the character span actually used by each sample."""
    random.seed(seed)
    spans = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(text) - seqlen * 10 - 1)
            j = i + seqlen * 10
            enc = tok(text[i:j], return_tensors="pt")
            if enc.input_ids.shape[1] >= seqlen:
                enc_off = tok(text[i:j], return_offsets_mapping=True)
                # first seqlen tokens are used (incl. BOS at position 0, whose offset is (0,0))
                end = max(e for (_, e) in enc_off["offset_mapping"][:seqlen])
                spans.append((i, i + end, enc.input_ids[0, :seqlen].clone()))
                break
    return spans


def overlaps(a0, a1, spans):
    return any(not (a1 <= s0 or a0 >= s1) for (s0, s1) in spans)


def build(tok):
    from datasets import load_dataset
    train = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(train["text"])
    t = time.time()
    cs = calib_spans(text, tok, a.calib_samples, a.seqlen, a.calib_seed)
    used = [(s, e) for (s, e, _) in cs]
    cov = sum(e - s for s, e in used)
    print(f"calibration: {len(cs)} spans, {cov} chars (with overlaps) of {len(text)} ({time.time()-t:.0f}s)")
    rng = random.Random(a.heldout_seed)
    held, held_spans, tries = [], [], 0
    while len(held) < a.n_heldout:
        tries += 1
        if tries > 200000:
            raise RuntimeError(f"could only find {len(held)} disjoint held-out spans")
        i = rng.randint(0, len(text) - a.seqlen * 10 - 1)
        j = i + a.seqlen * 10
        enc = tok(text[i:j], return_offsets_mapping=True)
        if len(enc["input_ids"]) < a.seqlen:
            continue
        end = i + max(e for (_, e) in enc["offset_mapping"][:a.seqlen])
        if overlaps(i, end, used) or overlaps(i, end, held_spans):
            continue
        held.append(torch.tensor(enc["input_ids"][:a.seqlen]))
        held_spans.append((i, end))
    # sanity: no held-out sequence equals any calibration sequence
    calib_set = {tuple(x.tolist()) for (_, _, x) in cs}
    assert not any(tuple(h.tolist()) in calib_set for h in held)
    ids = torch.stack(held)
    meta = {"source": "wikitext-2-raw-v1 train", "seqlen": a.seqlen, "n_heldout": a.n_heldout,
            "heldout_seed": a.heldout_seed, "calib_seed": a.calib_seed, "calib_samples": a.calib_samples,
            "tries": tries, "heldout_char_spans": held_spans, "calib_char_spans": used,
            "tokenizer": a.model_base}
    torch.save({"input_ids": ids, "meta": meta}, a.heldout_file)
    print(f"held-out: {ids.shape} saved to {a.heldout_file} after {tries} draws; disjoint from calibration: OK")
    return ids


tok = AutoTokenizer.from_pretrained(a.model_base)
if a.build_only or not os.path.exists(a.heldout_file):
    ids = build(tok)
    if a.build_only:
        raise SystemExit(0)
else:
    blob = torch.load(a.heldout_file)
    ids = blob["input_ids"]
    assert blob["meta"]["seqlen"] == a.seqlen

from modules.svdmodels import SVDModel

t0 = time.time()
ratio = float(re.search(r"_r(\d+\.\d+)", os.path.basename(a.model_path)).group(1))
model = SVDModel.load_model(model=AutoModelForCausalLM.from_pretrained(a.model_base, torch_dtype=torch.bfloat16),
                            ratio=ratio, model_path=a.model_path, SEQLEN=a.seqlen)
model = model.float() if a.dtype == "float32" else model.bfloat16()
model.to("cuda").eval()
nll, ntok = 0.0, 0
with torch.no_grad():
    for k in range(ids.shape[0]):
        x = ids[k:k + 1].to("cuda")
        logits = model(input_ids=x, use_cache=False).logits
        l = F.cross_entropy(logits[0, :-1].float(), x[0, 1:], reduction="sum")
        nll += l.double().item(); ntok += x.shape[1] - 1
ppl = float(torch.exp(torch.tensor(nll / ntok, dtype=torch.float64)))
res = {"model_path": a.model_path, "heldout_file": a.heldout_file, "dtype": a.dtype, "n_seq": int(ids.shape[0]),
       "n_tokens": ntok, "heldout_ppl": ppl, "seconds": time.time() - t0,
       "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30}
print(json.dumps(res, indent=1))
if a.out:
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
