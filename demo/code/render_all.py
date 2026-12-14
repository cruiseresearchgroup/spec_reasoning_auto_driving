import argparse, glob, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).parent
NAMES = {"r1": "Alpamayo-R1", "r15": "Alpamayo-R1.5", "autovla": "AutoVLA", "orion": "ORION"}
VARIANTS = {"3d": "3D M-RoPE SFT", "aarl": "FlatRoPE + AARL"}
def name_of(tgt):
    base, _, var = tgt.partition("_")
    return NAMES.get(base, base) + (f" ({VARIANTS.get(var, var)})" if var else "")

GPUS = {"Thor": "Jetson AGX Thor", "L40S": "L40S", "H100_NVL": "H100 NVL"}
ORDER = ["Thor", "L40S", "H100_NVL"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--packs", nargs="+", required=True, help="target=pack_root (pack_root/<scene>/)")
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--only_grid", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    packs = dict(p.split("=", 1) for p in args.packs)
    os.makedirs(args.videos, exist_ok=True)
    for tgt in sorted(os.listdir(args.out_dir)):
        if args.targets and tgt not in args.targets:
            continue
        base = tgt.partition("_")[0]
        pack_root = packs.get(tgt) or packs.get(base) or packs.get("r1" if base == "r15" else base)
        if not pack_root:
            print("no pack for", tgt); continue
        gpus = [g for g in ORDER if os.path.isdir(os.path.join(args.out_dir, tgt, g))]
        scenes = sorted({os.path.basename(os.path.dirname(p)) for g in gpus
                         for p in glob.glob(os.path.join(args.out_dir, tgt, g, "*", "decisions.json"))})
        for sc in scenes:
            if args.scenes and sc not in args.scenes:
                continue
            pdir = os.path.join(pack_root, sc)
            if not os.path.exists(os.path.join(pdir, "meta.json")):
                print("missing pack", pdir); continue
            runs = []
            for g in gpus:
                dp = os.path.join(args.out_dir, tgt, g, sc, "decisions.json")
                if os.path.exists(dp):
                    d = json.load(open(dp))
                    if sum(1 for r in d.values() if "error" not in r) >= 4:
                        runs.append((g, dp))
            jobs = []
            if not args.only_grid:
                jobs += [([(g, dp)], f"{tgt}_{sc}_{g}.mp4") for g, dp in runs]
            if len(runs) >= 2:
                jobs.append((runs, f"{tgt}_{sc}_{'+'.join(g for g, _ in runs)}.mp4"))
            for rr, name in jobs:
                outp = os.path.join(args.videos, name)
                newest = max(os.path.getmtime(dp) for _, dp in rr)
                if not args.force and os.path.exists(outp) and os.path.getmtime(outp) > newest:
                    continue
                cmd = [sys.executable, str(HERE / "render_demo_race.py"), "--pack_dir", pdir, "--target_name", name_of(tgt),
                       "--out", outp] + sum([["--run", f"{GPUS[g]}={dp}"] for g, dp in rr], [])
                print(">>", name, flush=True)
                r = subprocess.run(cmd, capture_output=True, text=True)
                print((r.stdout.strip().splitlines() or [""])[-1] if r.returncode == 0 else f"FAILED {name}: {r.stderr[-400:]}", flush=True)

if __name__ == "__main__":
    main()
