import glob, sys, json, torch, numpy as np
from collections import Counter
d_dir = sys.argv[1]; n_show = int(sys.argv[2]) if len(sys.argv) > 2 else 6
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/path/to/workspace/models/Alpamayo2-Edge")
files = sorted(glob.glob(f"{d_dir}/*.pt")); rows = []
for f in files:
    d = torch.load(f, weights_only=False, mmap=True)
    ids = d["output_token_ids"].tolist(); txt = d["cot_text"]
    nominal = "<NOMINAL>" in txt
    ft = d.get("first_step_top10"); margin = (ft["logprobs"][0] - ft["logprobs"][1]) if ft else None
    rows.append({"clip": d["clip_id"], "n": len(ids), "nominal": nominal, "anchor": d["has_anchor"], "nav": d["nav_text"],
                 "margin": margin, "p_first": float(np.exp(ft["logprobs"][0])) if ft else None, "txt": txt})
n = len(rows); nom = sum(r["nominal"] for r in rows)
print(f"clips={n} nominal={nom} ({100*nom/max(n,1):.0f}%) reasoning={n-nom} anchor_missing={sum(not r['anchor'] for r in rows)}")
print("nav:", Counter(r["nav"].split(" in ")[0] for r in rows).most_common())
rs = [r for r in rows if not r["nominal"]]
if rs:
    L = np.array([r["n"] for r in rs]); print(f"reasoning len: p10={np.percentile(L,10):.0f} p50={np.median(L):.0f} p90={np.percentile(L,90):.0f} max={L.max()} mean={L.mean():.1f}")
if any(r["p_first"] is not None for r in rows):
    pn = [r["p_first"] for r in rows if r["nominal"] and r["p_first"] is not None]; pr = [r["p_first"] for r in rs if r["p_first"] is not None]
    print(f"first-token prob: nominal clips mean={np.mean(pn) if pn else float('nan'):.3f} min={np.min(pn) if pn else float('nan'):.3f} | reasoning clips mean={np.mean(pr) if pr else float('nan'):.3f}")
for r in rs[:n_show]:
    print(f"--- {r['clip'][:8]} nav={r['nav']!r} n={r['n']} p1={r['p_first']}\n    {r['txt'][:400]!r}")
nn = [r for r in rows if r["nominal"]][:2]
for r in nn: print(f"--- NOMINAL {r['clip'][:8]} n={r['n']} p1={r['p_first']} {r['txt']!r}")
