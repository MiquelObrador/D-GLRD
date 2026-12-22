#!/usr/bin/env python3
"""Apply D-GLRD*'s 8-bit factor remapping to an existing low-rank (SVDLinearLayer) model, with NO refinement.

Input : state dict with <name>.u_linear.weight (out,k), <name>.vt_linear.weight (k,in) [, <name>.u_linear.bias]
        (format of baselines/svd_llm.py and D_GLRD.py outputs).
Output: {'model_state_dict': ...} in the D-GLRD* format (us_quan/vt_quan uint8, us_absmax/vt_absmax, tuple_info_tensor),
        loadable by SVDModel.load_dobi_model, i.e. by scripts/evaluate_remapping.sh and evaluation/ppl_fp32.py --loader dobi.

The remapping uses the code of this repository: each factor pair is wrapped in modules.modules.DobiSVDLinearLayer and
.pack()-ed, then .eval().bfloat16() — exactly the three calls D_GLRD_remapping.py makes after refinement
(D_GLRD_remapping.py: "svd_layer.pack(); svd_layer.eval().bfloat16()"). Non-factor weights (embeddings, norms, lm_head)
come from the base model loaded in bf16, as in D_GLRD_remapping.py. Ranks are taken from the input factors.
pack() needs CUDA (bitsandbytes 0.45.5 has no CPU quantize). --smoke-cpu replaces bnb quantize/dequantize with a
pure-torch nearest-code emulation for CPU tests ONLY (never for reported results).

Also reports, per matrix, the relative Frobenius error of the remapped product vs the unquantised factor product
(||U'V'^T - UV^T||_F / ||UV^T||_F) and the exact byte accounting.
"""
import argparse, json, os, sys, time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--code-root", required=True, help="frozen code snapshot (modules/, utils/)")
ap.add_argument("--model-base", default="huggyllama/llama-7b")
ap.add_argument("--svd-path", required=True, help="input low-rank state dict (SVDLinearLayer format)")
ap.add_argument("--out", required=True, help="output .pt (D-GLRD* format). Written atomically (tmp + rename).")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--stats-json", default=None, help="per-matrix error / byte stats (default: <out>.stats.json)")
ap.add_argument("--smoke-cpu", action="store_true", help="TEST ONLY: CPU, torch emulation of bnb quantize")
ap.add_argument("--max-layers", type=int, default=0, help="TEST ONLY: remap only the first N decoder layers")
a = ap.parse_args()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

sys.path.insert(0, os.path.abspath(a.code_root))
if a.smoke_cpu:
    a.device = "cpu"
    import bitsandbytes as bnb  # noqa: E402

    def _q(A, code=None, absmax=None, out=None):
        code = code.to(A.device)
        am = A.abs().max().reshape(1).float()
        x = (A.float() / am).reshape(-1, 1)
        idx = (x - code.reshape(1, -1)).abs().argmin(dim=1).to(torch.uint8).reshape(A.shape)
        return idx, (am, code)

    def _dq(A, code=None, out=None):
        return code.to(A.device)[A.long()]

    bnb.functional.quantize = _q
    bnb.functional.dequantize_no_absmax = _dq
    print("!!! --smoke-cpu: bitsandbytes quantize/dequantize EMULATED in torch. Test only, not a reportable model. !!!")

from transformers import AutoModelForCausalLM  # noqa: E402
from modules.modules import DobiSVDLinearLayer, DOBI_dequantize  # noqa: E402
from utils.utils import replace_module_by_name  # noqa: E402

t0 = time.time()
dev = torch.device(a.device)
print(f"Loading base model {a.model_base} (bf16, CPU) ...", flush=True)
model = AutoModelForCausalLM.from_pretrained(a.model_base, torch_dtype=torch.bfloat16)
for p in model.parameters():
    p.requires_grad_(False)
og_bytes_fp16 = 2 * sum(p.numel() for p in model.parameters())   # dense fp16 model, as dglrd_star_h015_size.txt
print(f"Loading factors {a.svd_path} (mmap) ...", flush=True)
sd = torch.load(a.svd_path, map_location="cpu", mmap=True)
if isinstance(sd, dict) and "model_state_dict" in sd:
    sd = sd["model_state_dict"]

names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n != "lm_head"]
if a.max_layers:
    names = [n for n in names if ".layers." in n and int(n.split(".layers.")[1].split(".")[0]) < a.max_layers]
missing = [n for n in names if f"{n}.u_linear.weight" not in sd]
if missing and not a.max_layers:
    sys.exit(f"ERROR: {len(missing)} linear layers have no factors in {a.svd_path}, e.g. {missing[:3]}")

stats, tot_dense, tot_bytes, tot_params = {}, 0, 0, 0
with torch.no_grad():
    for i, name in enumerate(names):
        u = sd[f"{name}.u_linear.weight"].to(dev).float()       # (out, k) = U sqrt(S)
        vt = sd[f"{name}.vt_linear.weight"].to(dev).float()     # (k, in)  = sqrt(S) V^T (S^-1 for SVD-LLM)
        b = sd.get(f"{name}.u_linear.bias", None)
        b = b.to(dev).float() if b is not None else None
        out_f, k = u.shape
        in_f = vt.shape[1]
        W_ref = u @ vt
        layer = DobiSVDLinearLayer(vt_parameter=vt.clone(), u_parameter=u.clone(), bias=b).to(dev)
        layer.pack()
        layer.eval().bfloat16()          # as D_GLRD_remapping.py (absmax / overflow stored in bf16 in the saved file)
        ti = (layer.tuple_info_type, layer.tuple_info_tensor) if layer.tuple_info_type is not None else None
        dus, dvt = DOBI_dequantize(layer.us_quan, layer.vt_quan, layer.us_absmax, layer.vt_absmax, ti,
                                   target_dtype=torch.float32)
        rel = ((dus @ dvt - W_ref).norm() / W_ref.norm()).item()
        nbytes = sum(p.numel() * p.element_size() for p in layer.parameters() if p is not None)
        # bytes as stored by the loader (absmax/overflow are fp16 there = same size as bf16)
        dense = 2 * out_f * in_f
        stats[name] = {"shape": [out_f, in_f], "rank": k, "rel_fro_err": rel, "bytes": nbytes, "dense_fp16_bytes": dense,
                       "byte_ratio": nbytes / dense, "param_ratio_16bit": k * (out_f + in_f) / (out_f * in_f)}
        tot_dense += dense; tot_bytes += nbytes; tot_params += k * (out_f + in_f)
        replace_module_by_name(model, name, layer.to("cpu"))
        del u, vt, W_ref, dus, dvt
        if (i + 1) % 7 == 0 or i == len(names) - 1:
            print(f"[{i+1}/{len(names)}] {name} k={k} rel_err={rel:.4e} byte_ratio={nbytes/dense:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

by_type = {}
for n, s in stats.items():
    t = n.split(".")[-1]
    by_type.setdefault(t, []).append(s["rel_fro_err"])
model_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
summary = {"input": a.svd_path, "output": a.out, "n_matrices": len(stats),
           "whole_model_bytes": model_bytes, "whole_model_byte_ratio_vs_fp16_dense": model_bytes / og_bytes_fp16,
           "linear_byte_ratio_vs_fp16_dense": tot_bytes / tot_dense,
           "linear_param_ratio_16bit_equiv": tot_params / (tot_dense / 2),
           "mean_rel_fro_err_by_type": {t: sum(v) / len(v) for t, v in by_type.items()},
           "smoke_cpu": a.smoke_cpu, "seconds": time.time() - t0}
print(json.dumps(summary, indent=2), flush=True)
sj = a.stats_json or (a.out + ".stats.json")
json.dump({"summary": summary, "per_matrix": stats}, open(sj, "w"), indent=1)

tmp = a.out + ".tmp"
torch.save({"model_state_dict": model.state_dict()}, tmp)
os.replace(tmp, a.out)
print(f"Saved {a.out} ({os.path.getsize(a.out)/1e9:.2f} GB) in {time.time()-t0:.0f}s", flush=True)
