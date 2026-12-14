import glob, json, os, re, sys
d = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "results_offshelf"
NAMES = {"r1": "Alpamayo-R1", "r15": "Alpamayo-R1.5", "autovla": "AutoVLA", "orion": "ORION"}
VAR = {"flat": "FlatRoPE SFT", "flat16": "FlatRoPE SFT e16 (paper)", "3d": "3D M-RoPE SFT", "aarl": "FlatRoPE+AARL"}
GPUS = {"Thor": "Jetson AGX Thor", "L40S": "L40S", "H100_NVL": "H100 NVL"}
ORDER = ["Thor", "L40S", "H100_NVL"]
import importlib.util as _u, os as _os
_sp=_u.spec_from_file_location("offshelf_load", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "offshelf_load.py")); _m=_u.module_from_spec(_sp); _sp.loader.exec_module(_m)
pooled = "--own_ar" not in sys.argv
rows = [dict(t=t, v=v, g=g, **r) for (t, v, g), r in _m.speedups(_m.load_cells(d), pooled=pooled, acc_pooled_gpus=True).items()]
rows.sort(key=lambda r: (list(NAMES).index(r["t"]), list(VAR).index(r["v"]), ORDER.index(r["g"])))
md = "--md" in sys.argv
hdr = ["target", "draft", "GPU", "clips", "accept (this GPU)", "accept (all GPUs)", "reasoning x", "e2e x"]
if pooled: hdr[-2:] = ["reasoning x (pooled AR)", "e2e x (pooled AR)"]
out = [[NAMES[r["t"]], VAR[r["v"]], GPUS[r["g"]], str(r["n"]), f"{r['acc_own']:.2f}/{r['k']}", f"{r['acc']:.2f}/{r['k']}", f"{r['rs']:.2f}", f"{r['e2']:.2f}"] for r in rows]
if md:
    print("| " + " | ".join(hdr) + " |"); print("|" + "---|" * len(hdr))
    for o in out: print("| " + " | ".join(o) + " |")
else:
    w = [max(len(x) for x in col) for col in zip(hdr, *out)] if out else [len(h) for h in hdr]
    print("  ".join(h.ljust(w[i]) for i, h in enumerate(hdr)))
    for o in out: print("  ".join(x.ljust(w[i]) for i, x in enumerate(o)))
