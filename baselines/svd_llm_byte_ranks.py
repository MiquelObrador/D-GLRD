#!/usr/bin/env python3
"""SVD-LLM (W) compression at the ranks needed for a BYTE budget after 8-bit remapping.

Why: D-GLRD* (and Dobi-SVD) store each factor pair in 8 bits with the remapping of modules.DobiSVDLinearLayer.pack():
min(m,n) x k entries of U*sqrt(S) and of sqrt(S)*V^T quantised to uint8 + an fp16 overflow block of (max-min) x k.
Bytes = 2*max(m,n)*k (+4k absmax) vs 2*m*n for the dense fp16 matrix, i.e. byte ratio = k/min(m,n).
So a remapped model at byte ratio r needs k = r*min(m,n) per matrix (LLaMA-7B, r=0.6: k = 2457 everywhere), much larger
than the r0.6 SVD-LLM parameter-budget rank r*m*n/(m+n) (1216 attention / 1792 MLP after SVD-LLM's rounding to 32).

How: baselines/svd_llm.py is run UNMODIFIED (runpy) after replacing utils.utils.get_truncate (the only rank
rule it uses) by the byte rule. Whitening (Cholesky of X^T X over the calibration set), SVD and the U*sqrt(S) /
sqrt(S)*V^T*S^-1 split are exactly SVD-LLM's. Output: SVDLinearLayer state dict (fp32 factors) as svd_llm.py writes it,
in --output-dir-base, file SVD_LLM_<model>_r<ratio>_cs<n>_s<seed>.pt (the 'r' in the file name is the BYTE ratio here).

Usage:
  python baselines/svd_llm_byte_ranks.py [--byte-ratio 0.6] [--rank-step 1] -- <svd_llm.py args>
  python baselines/svd_llm_byte_ranks.py --show-ranks-only      (CPU, prints LLaMA-7B ranks/bytes; no model)
  python baselines/svd_llm_byte_ranks.py -- --help              (svd_llm.py's own help)
"""
import argparse, os, runpy, sys

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--code-root", required=True)
ap.add_argument("--byte-ratio", type=float, default=0.6)
ap.add_argument("--rank-step", type=int, default=1,
                help="1 (default): k = floor(r*min(m,n)) = closest byte match from below (2457 for LLaMA-7B r0.6). "
                     "32: Dobi/D-GLRD* uniform fallback rule get_dobi_truncate (2432).")
ap.add_argument("--show-ranks-only", action="store_true")
ap.add_argument("-h", "--wrapper-help", action="store_true")
a, rest = ap.parse_known_args()
if a.wrapper_help:
    print(__doc__); sys.exit(0)
if rest and rest[0] == "--":
    rest = rest[1:]

code_root = os.path.abspath(a.code_root)
sys.path.insert(0, code_root)
import utils.utils as U  # noqa: E402  (same module object svd_llm.py will import)

_seen = {}


def byte_truncate(in_features, out_features, ratio=None, rank_step=32):
    """Replacement for utils.utils.get_truncate inside svd_llm.py. 'ratio' (svd_llm.py --ratio) is ignored on purpose."""
    k = max(1, int(a.byte_ratio * min(in_features, out_features)))
    if a.rank_step > 1 and k >= a.rank_step:
        k = k // a.rank_step * a.rank_step
    key = (in_features, out_features)
    if key not in _seen:
        _seen[key] = k
        m, n = in_features, out_features
        print(f"[e8 byte-rank] shape {m}x{n}: k={k} | params ratio {k*(m+n)/(m*n):.4f} | 8-bit remap byte ratio "
              f"{2*max(m,n)*k/(2*m*n):.5f} (+absmax {4*k/(2*m*n):.6f})", flush=True)
    return k


if a.show_ranks_only:
    shapes = [(4096, 4096)] * 4 + [(11008, 4096)] * 2 + [(4096, 11008)]
    tot_d = tot_b = tot_p = 0
    for (m, n) in shapes:
        k = byte_truncate(m, n)
        tot_d += 2 * m * n; tot_b += 2 * max(m, n) * k + 4 * k; tot_p += k * (m + n)
    print(f"LLaMA-7B per decoder layer: byte ratio incl. absmax {tot_b/tot_d:.5f}, 16-bit param ratio {tot_p/(tot_d/2):.4f}")
    sys.exit(0)

U.get_truncate = byte_truncate
script = os.path.join(code_root, "baselines", "svd_llm.py")
print(f"[e8 byte-rank] running {script} with get_truncate -> k = floor({a.byte_ratio}*min(m,n))"
      f"{'' if a.rank_step <= 1 else f' rounded down to {a.rank_step}'}; args: {rest}", flush=True)
sys.argv = [script] + rest
runpy.run_path(script, run_name="__main__")
print(f"[e8 byte-rank] distinct shapes/ranks used: {_seen}", flush=True)
