import glob, json, os, sys
import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "out"
md = "--md" in sys.argv
NAMES = {"r1": "Alpamayo-R1", "r15": "Alpamayo-R1.5", "autovla": "AutoVLA", "orion": "ORION (LM)"}
VARIANTS = {"3d": "3D M-RoPE SFT", "aarl": "FlatRoPE+AARL"}
def name_of(tgt):
    base, _, var = tgt.partition("_")
    return NAMES.get(base, base) + (f" {VARIANTS.get(var, var)}" if var else " FlatRoPE SFT")

GPUS = {"Thor": "Jetson AGX Thor", "L40S": "L40S", "H100_NVL": "H100 NVL"}
rows = []
for tgt in sorted(os.listdir(out)):
    for gpu in sorted(os.listdir(os.path.join(out, tgt))):
        recs = []
        n_scenes = 0
        for dp in sorted(glob.glob(os.path.join(out, tgt, gpu, "*", "decisions.json"))):
            d = json.load(open(dp)); n_scenes += 1
            recs += [r for r in d.values() if "error" not in r]
        if not recs:
            continue
        m = lambda k: float(np.mean([r.get(k, 0.0) or 0.0 for r in recs]))
        rows.append(dict(target=name_of(tgt), gpu=GPUS.get(gpu, gpu), scenes=n_scenes, n=len(recs),
                         prefill=m("prefill_ms"), ar=m("ar_reason_ms"), sp=m("sp_reason_ms"), head=m("diffusion_ms"),
                         e2e_ar=m("e2e_ar_ms"), e2e_sp=m("e2e_sp_ms"), acc=m("avg_accept"), tok=m("n_tokens_ar"),
                         same=float(np.mean([r["same_text"] for r in recs]))))
hdr = ["target", "GPU", "scenes", "decisions", "prefill ms", "AR reasoning ms", "spec reasoning ms", "traj head ms",
       "e2e AR ms", "e2e spec ms", "reasoning speedup", "e2e speedup", "accept/step", "tokens", "same text"]
fmt = lambda r: [r["target"], r["gpu"], r["scenes"], r["n"], f"{r['prefill']:.0f}", f"{r['ar']:.0f}", f"{r['sp']:.0f}",
                 f"{r['head']:.0f}", f"{r['e2e_ar']:.0f}", f"{r['e2e_sp']:.0f}", f"{r['ar']/max(r['sp'],1e-6):.2f}x",
                 f"{r['e2e_ar']/max(r['e2e_sp'],1e-6):.2f}x", f"{r['acc']:.1f}", f"{r['tok']:.1f}", f"{r['same']:.2f}"]
if md:
    print("| " + " | ".join(hdr) + " |"); print("|" + "---|" * len(hdr))
    for r in rows:
        print("| " + " | ".join(str(x) for x in fmt(r)) + " |")
else:
    w = [max(len(h), max((len(str(fmt(r)[i])) for r in rows), default=0)) for i, h in enumerate(hdr)]
    print("  ".join(h.ljust(w[i]) for i, h in enumerate(hdr)))
    for r in rows:
        print("  ".join(str(x).ljust(w[i]) for i, x in enumerate(fmt(r))))
