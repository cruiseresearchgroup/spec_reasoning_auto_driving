import re, sys
import numpy as np

def load(p):
    d = {}
    for m in re.finditer(r"CLIP (\d+) (\S+) acc=([\d.]+) n_iter=(\d+) ar_tok=(\d+) sp_tok=(\d+)", open(p).read()):
        d[m.group(2)] = dict(acc=float(m.group(3)), it=int(m.group(4)), ar=int(m.group(5)), sp=int(m.group(6)))
    return d

a, b = load(sys.argv[1]), load(sys.argv[2]); la, lb = (sys.argv[3:5] + ["A", "B"])[:2]
common = [k for k in a if k in b]
print(f"{la}: {len(a)} clips, {lb}: {len(b)} clips, common {len(common)}")
if not common:
    sys.exit()
acc_a = np.array([a[k]["acc"] for k in common]); acc_b = np.array([b[k]["acc"] for k in common])
ar_same = sum(a[k]["ar"] == b[k]["ar"] for k in common); sp_same = sum(a[k]["sp"] == b[k]["sp"] for k in common)
ident = sum(abs(a[k]["acc"] - b[k]["acc"]) < 1e-6 and a[k]["it"] == b[k]["it"] for k in common)
wa = sum(a[k]["acc"] * a[k]["it"] for k in common) / sum(a[k]["it"] for k in common)
wb = sum(b[k]["acc"] * b[k]["it"] for k in common) / sum(b[k]["it"] for k in common)
print(f"mean accept (iter-weighted) {la} {wa:.3f}  {lb} {wb:.3f}  diff {wa-wb:+.3f}")
print(f"identical clips {ident}/{len(common)} ({100*ident/len(common):.0f}%); same AR token count {ar_same}; same spec token count {sp_same}")
d = acc_a - acc_b
print(f"per-clip acc diff: mean {d.mean():+.3f}, >+1 on {(d>1).sum()}, <-1 on {(d<-1).sum()}, max {d.max():+.2f}, min {d.min():+.2f}")
big = sorted(common, key=lambda k: -abs(a[k]["acc"] - b[k]["acc"]))[:8]
for k in big:
    print(f"  {k[:8]} {la} acc={a[k]['acc']:.2f} it={a[k]['it']} ar={a[k]['ar']} sp={a[k]['sp']} | {lb} acc={b[k]['acc']:.2f} it={b[k]['it']} ar={b[k]['ar']} sp={b[k]['sp']}")
