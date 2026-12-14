import argparse, glob, json, os, re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TARGETS = ["r1", "r15", "autovla", "orion"]
TNAME = {"r1": "Alpamayo-R1", "r15": "Alpamayo-R1.5", "autovla": "AutoVLA", "orion": "ORION"}
VARIANTS = ["3d", "flat", "aarl"]
VNAME = {"flat": "FlatRoPE", "3d": "3D M-RoPE", "aarl": "FlatRoPE+AARL", "flat16": "FlatRoPE (e16)"}
GPUS = ["Thor", "L40S", "H100_NVL"]
GNAME = {"Thor": "Jetson AGX Thor", "L40S": "L40S", "H100_NVL": "H100 NVL"}
GCOLOR = {"Thor": "#eb6834", "L40S": "#1baf7a", "H100_NVL": "#2a78d6"}
VCOLOR = {"flat": "#2a78d6", "3d": "#eb6834", "aarl": "#1baf7a", "flat16": "#2a78d6"}

def load_demo(out_dir):
    rows = {}
    for tdir in sorted(os.listdir(out_dir)):
        t, _, v = tdir.partition("_"); v = v or "flat"
        if t not in TARGETS:
            continue
        for g in GPUS:
            recs = []
            for f in glob.glob(os.path.join(out_dir, tdir, g, "*", "decisions.json")):
                recs += list(json.load(open(f)).values())
            if not recs:
                continue
            ar_e2e = sum(r["e2e_ar_ms"] for r in recs); sp_e2e = sum(r["e2e_sp_ms"] for r in recs)
            ar_r = sum(r.get("ar_reason_ms", r.get("ar_body_ms", 0)) for r in recs)
            sp_r = sum(r["sp_reason_ms"] for r in recs)
            acc = float(np.mean([r["avg_accept"] for r in recs]))
            rows[(t, v, g)] = dict(acc=acc, rs=ar_r / sp_r, e2=ar_e2e / sp_e2e, n=len(recs))
    return rows

def load_offshelf(d, pooled=True, acc_pooled_gpus=False):
    import importlib.util as _u
    sp = _u.spec_from_file_location("offshelf_load", os.path.join(os.path.dirname(os.path.abspath(__file__)), "offshelf_load.py"))
    m = _u.module_from_spec(sp); sp.loader.exec_module(m)
    return {k: dict(acc=r["acc"], rs=r["rs"], e2=r["e2"], n=r["n"]) for k, r in m.speedups(m.load_cells(d), pooled=pooled, acc_pooled_gpus=acc_pooled_gpus).items()}

METRICS = [("acc", "accept", "Accepted tokens / step", None),
           ("rs", "reasoning", "Reasoning speedup (×)", 1.0),
           ("e2", "e2e", "End-to-end speedup (×)", 1.0)]

def draw_metric(rows, key, ylabel, ref, targets, variants, gpus, out, labels=True, title=None):
    variants = [v for v in variants if any((t, v, g) in rows for t in targets for g in gpus)]
    if not variants:
        return None
    nb = len(gpus); w = 0.8 / nb
    fig, axes = plt.subplots(1, len(variants), figsize=(1.2 + 1.35 * len(targets) * len(variants) * 0.9, 2.9),
                             sharey=True, constrained_layout=True, squeeze=False)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))
    axes = axes[0]
    x = np.arange(len(targets))
    for ax, v in zip(axes, variants):
        for i, g in enumerate(gpus):
            vals = [rows.get((t, v, g), {}).get(key, np.nan) for t in targets]
            bars = ax.bar(x - 0.4 + w * (i + 0.5), vals, w * 0.92, color=GCOLOR[g], label=GNAME[g], linewidth=0)
            if labels:
                for b, val in zip(bars, vals):
                    if np.isfinite(val):
                        ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.1f}" if key == "acc" else f"{val:.2f}",
                                ha="center", va="bottom", fontsize=6.5, color="#333333")
        if ref is not None:
            ax.axhline(ref, color="#888888", linewidth=0.8, linestyle=":")
        ax.set_xticks(x); ax.set_xticklabels([TNAME[t] for t in targets], fontsize=7.5)
        ax.grid(axis="x", visible=False)
        if len(variants) > 1:
            ax.set_title(VNAME[v], fontsize=9)
    axes[0].set_ylabel(ylabel)
    top = max(ax.get_ylim()[1] for ax in axes); axes[0].set_ylim(0, top * 1.10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(gpus), fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    if title:
        fig.suptitle(title, fontsize=10, y=1.08)
    fig.savefig(out); fig.savefig(os.path.splitext(out)[0] + ".png", dpi=200); plt.close(fig)
    return out

def draw_gpu_grid(rows, g, targets, variants, out, labels=True, title=None, zoom=1.0):
    variants = [v for v in variants if any((t, v, g) in rows for t in targets)]
    targets = [t for t in targets if any((t, v, g) in rows for v in variants)]
    if not variants or not targets:
        return None
    nr, nc = len(targets), len(METRICS)
    fig, axes = plt.subplots(nr, nc, figsize=(7.2, 1.9 * nr + 0.6), constrained_layout=True, squeeze=False)
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - 0.14 / nr))
    x = np.arange(len(variants))
    for r, t in enumerate(targets):
        for c, (key, _, ylabel, ref) in enumerate(METRICS):
            ax = axes[r][c]
            vals = [rows.get((t, v, g), {}).get(key, np.nan) for v in variants]
            bars = ax.bar(x, vals, 0.62, color=[VCOLOR[v] for v in variants], linewidth=0)
            fin = [v for v in vals if np.isfinite(v)]
            if fin:
                lo, hi = min(fin), max(fin); span = max(hi - lo, 0.02 * hi, 1e-6)
                ax.set_ylim(max(0.0, lo - zoom * span), hi + 0.45 * span)
            if labels:
                for b, val in zip(bars, vals):
                    if np.isfinite(val):
                        ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.2f}", ha="center", va="bottom", fontsize=7, color="#333333")
            ax.set_xticks(x); ax.set_xticklabels([VNAME[v].replace("FlatRoPE+AARL", "+AARL") for v in variants], fontsize=7)
            ax.grid(axis="x", visible=False)
            ax.tick_params(axis="y", labelsize=7)
            if r == 0:
                ax.set_title(ylabel, fontsize=8.5)
            if c == 0:
                ax.set_ylabel(TNAME[t], fontsize=8.5, weight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=VCOLOR[v]) for v in variants]
    fig.legend(handles, [VNAME[v] for v in variants], loc="upper center", ncol=len(variants), fontsize=8, bbox_to_anchor=(0.55, 1.0))
    fig.suptitle(title or GNAME[g], fontsize=10, weight="bold", x=0.01, ha="left", y=0.995)
    fig.savefig(out); fig.savefig(os.path.splitext(out)[0] + ".png", dpi=200); plt.close(fig)
    return out

def draw_gpu(rows, g, targets, variants, out, labels=True, title=None, zoom=None):
    if zoom is not None:
        return draw_gpu_grid(rows, g, targets, variants, out, labels=labels, title=title, zoom=zoom)
    """One figure for one GPU: three panels (accept / reasoning / e2e), x = datasets, one bar per draft variant."""
    variants = [v for v in variants if any((t, v, g) in rows for t in targets)]
    targets = [t for t in targets if any((t, v, g) in rows for v in variants)]
    if not variants or not targets:
        return None
    nb = len(variants); w = 0.8 / nb
    fig, axes = plt.subplots(1, 3, figsize=(2.0 + 1.1 * len(targets) * 3, 3.1), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.86))
    x = np.arange(len(targets))
    for ax, (key, _, ylabel, ref) in zip(axes, METRICS):
        for i, v in enumerate(variants):
            vals = [rows.get((t, v, g), {}).get(key, np.nan) for t in targets]
            bars = ax.bar(x - 0.4 + w * (i + 0.5), vals, w * 0.92, color=VCOLOR[v], label=VNAME[v], linewidth=0)
            if labels:
                for b, val in zip(bars, vals):
                    if np.isfinite(val):
                        ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.1f}" if key == "acc" else f"{val:.2f}",
                                ha="center", va="bottom", fontsize=6.5, color="#333333")
        allv = [rows[(t, v, g)][key] for t in targets for v in variants if (t, v, g) in rows]
        if zoom is not None and allv:
            lo, hi = min(allv), max(allv); span = max(hi - lo, 1e-6)
            ax.set_ylim(max(0.0, lo - zoom * span), hi + 0.35 * span)
        else:
            if ref is not None:
                ax.axhline(ref, color="#888888", linewidth=0.8, linestyle=":")
            ax.set_ylim(0, ax.get_ylim()[1] * 1.10)
        ax.set_xticks(x); ax.set_xticklabels([TNAME[t] for t in targets], fontsize=7.5)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(ylabel)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(variants), fontsize=8.5, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(title or GNAME[g], fontsize=10.5, weight="bold", x=0.01, ha="left", y=0.995)
    fig.savefig(out); fig.savefig(os.path.splitext(out)[0] + ".png", dpi=200); plt.close(fig)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--by", choices=["gpu", "metric"], default="gpu",
                    help="gpu: one figure per GPU (3 metric panels, bars = drafts); metric: one figure per metric (panels = drafts, bars = GPUs)")
    ap.add_argument("--source", choices=["demo", "offshelf"], required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--gpus", nargs="+", default=["Thor", "H100_NVL"])
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    ap.add_argument("--variants", nargs="+", default=["3d", "flat", "aarl"])
    ap.add_argument("--out", required=True, help="output stem/path: --by gpu -> <stem>_<GPU>.pdf; --by metric -> <stem>_accept/_reasoning/_e2e.pdf (+ .png twins)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--no_labels", action="store_true", help="omit the value printed on top of every bar")
    ap.add_argument("--zoom", type=float, default=None,
                    help="per-panel y-axis zoom: start the axis at min(value) - ZOOM*(max-min) instead of 0 (e.g. 1.0); "
                         "bars no longer start at zero, so the figure caption must say so")
    ap.add_argument("--own_ar", action="store_true", help="offshelf: per-run AR baseline instead of the pooled AR baseline per (target, GPU)")
    ap.add_argument("--acc_all_gpus", action="store_true", help="offshelf: acceptance pooled over all GPUs per draft (same acceptance bar on every GPU figure)")
    ap.add_argument("--r15_flat16", action="store_true",
                    help="use the paper's R1.5 FlatRoPE checkpoint (SFT epoch 16 = AARL init, variant 'flat16') as the R1.5 FlatRoPE bar")
    args = ap.parse_args()
    rows = load_demo(args.dir) if args.source == "demo" else load_offshelf(args.dir, pooled=not args.own_ar, acc_pooled_gpus=args.acc_all_gpus)
    if args.r15_flat16:
        for (t, v, g) in list(rows):
            if t == "r15" and v == "flat16":
                rows[("r15", "flat", g)] = rows[(t, v, g)]
    gpus = [g for g in args.gpus if any(k[2] == g for k in rows)]
    targets = [t for t in args.targets if any(k[0] == t and k[2] in gpus for k in rows)]
    if not targets:
        raise SystemExit("no data found")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#dddddd", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
    stem, ext = os.path.splitext(args.out); ext = ext or ".pdf"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.by == "gpu":
        for g in gpus:
            o = draw_gpu(rows, g, targets, args.variants, f"{stem}_{g}{ext}", labels=not args.no_labels, title=args.title, zoom=args.zoom)
            print("wrote", o)
    else:
        for key, suffix, ylabel, ref in METRICS:
            o = draw_metric(rows, key, ylabel, ref, targets, args.variants, gpus, f"{stem}_{suffix}{ext}",
                            labels=not args.no_labels, title=args.title)
            print("wrote", o)
    for t in targets:
        for v in args.variants:
            for g in gpus:
                r = rows.get((t, v, g))
                if r:
                    print(f"  {TNAME[t]:14s} {VNAME[v]:14s} {GNAME[g]:16s} n={r['n']:4d} acc={r['acc']:.2f} reasoning={r['rs']:.2f}x e2e={r['e2']:.2f}x")

if __name__ == "__main__":
    main()
