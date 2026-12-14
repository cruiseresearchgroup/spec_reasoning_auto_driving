import glob, json, os, re

TARGETS = ["r1", "r15", "autovla", "orion"]
PAT = re.compile(r"(r1|r15|autovla|orion)_(flat|flat16|3d|aarl)_(Thor|L40S|H100_NVL)\.(json|log)$")

def _r15_reconstruct(r):
    a, s_, rs = r["ar_tps"], r["sp_tps"], r["reasoning_speedup"]
    apf, spf = r["ar_prefill_hook_s_total"], r["sp_prefill_hook_s_total"]
    T = (rs * spf - apf) / (rs / s_ - 1.0 / a)
    return T, T / a, apf, T, T / s_, spf

def load_cells(d):
    cells = {}
    for f in sorted(glob.glob(os.path.join(d, "*.json")) + glob.glob(os.path.join(d, "orion_*.log"))):
        m = PAT.match(os.path.basename(f))
        if not m:
            continue
        t, v, g, _ = m.groups()
        try:
            if t == "orion":
                s = open(f).read()
                ar = re.findall(r"AR:\s+prefill ([\d.]+)s decode ([\d.]+)s \((\d+) tok", s)
                sp = re.findall(r"Spec:\s+prefill ([\d.]+)s decode ([\d.]+)s \((\d+) tok", s)
                acc = re.findall(r"ACCEPT_PER_ITER ([\d.]+)", s)
                if not (ar and sp and acc):
                    continue
                apf, adec, atok = map(float, ar[-1]); spf, sdec, stok = map(float, sp[-1])
                cell = dict(ar_tok=atok, ar_t=apf + adec, ar_pf=apf, sp_tok=stok, sp_t=spf + sdec, sp_pf=spf,
                            acc=float(acc[-1]) + 1, n=300, k=16)
            elif t == "r1":
                j = json.load(open(f)); P = j["per_clip"]
                cell = dict(ar_tok=sum(c["ar_tokens"] for c in P), ar_t=sum(c["ar_time"] for c in P),
                            ar_pf=sum(c.get("ar_prefill_hook", 0) for c in P), sp_tok=sum(c["sp_tokens"] for c in P),
                            sp_t=sum(c["sp_time"] for c in P), sp_pf=sum(c.get("sp_prefill_hook", 0) for c in P),
                            acc=j["avg_iter_tokens"], n=j["num_clips_evaluated"], k=j["block_size"])
            elif t == "r15":
                r = list(json.load(open(f)).values())[0]
                if "ar_tok" in r:
                    raw = (r["ar_tok"], r["ar_t"], r["ar_prefill_hook_s_total"], r["sp_tok"], r["sp_t"], r["sp_prefill_hook_s_total"])
                else:
                    raw = _r15_reconstruct(r)
                cell = dict(zip(("ar_tok", "ar_t", "ar_pf", "sp_tok", "sp_t", "sp_pf"), raw))
                cell.update(acc=r["avg_accept"], n=r["clips"], k=int(r["block"]))
            else:
                j = json.load(open(f)); C = list(j["clips"].values())
                if not C:
                    continue
                cell = dict(ar_tok=sum(c["ar_tokens"] for c in C), ar_t=sum(c["ar_total_s"] for c in C),
                            ar_pf=sum(c["ar_prefill_s"] for c in C), sp_tok=sum(c["sp_tokens"] for c in C),
                            sp_t=sum(c["sp_total_s"] for c in C), sp_pf=sum(c["sp_prefill_s"] for c in C),
                            acc=sum(c["accept_sum"] for c in C) / max(sum(c["n_iter"] for c in C), 1), n=len(C), k=j["block_size"])
        except Exception as ex:
            print("skip", f, ex); continue
        cells[(t, v, g)] = cell
    return cells

def speedups(cells, pooled=True, acc_pooled_gpus=False):
    out = {}
    groups = {}; vgroups = {}
    for (t, v, g), c in cells.items():
        groups.setdefault((t, g), []).append(c); vgroups.setdefault((t, v), []).append(c)
    for (t, v, g), c in cells.items():
        G = groups[(t, g)] if pooled else [c]
        ar_e2e = sum(x["ar_tok"] for x in G) / sum(x["ar_t"] for x in G)
        ar_dec = sum(x["ar_tok"] for x in G) / sum(x["ar_t"] - x["ar_pf"] for x in G)
        acc = c["acc"]
        if acc_pooled_gpus:
            V = vgroups[(t, v)]
            its = [x["sp_tok"] / x["acc"] for x in V]
            acc = sum(x["acc"] * i for x, i in zip(V, its)) / sum(its)
        out[(t, v, g)] = dict(acc=acc, acc_own=c["acc"], n=c["n"], k=c["k"],
                              e2=(c["sp_tok"] / c["sp_t"]) / ar_e2e, rs=(c["sp_tok"] / (c["sp_t"] - c["sp_pf"])) / ar_dec,
                              e2_own=(c["sp_tok"] / c["sp_t"]) / (c["ar_tok"] / c["ar_t"]),
                              rs_own=(c["sp_tok"] / (c["sp_t"] - c["sp_pf"])) / (c["ar_tok"] / (c["ar_t"] - c["ar_pf"])))
    return out
