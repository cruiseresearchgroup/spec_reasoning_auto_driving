import argparse, glob, json, math, os, pickle, shutil

import numpy as np
from PIL import Image

S = "/path/to/workspace/data/nuplan_test"
CAMS = {"front": "front_camera_paths", "front_left": "front_left_camera_paths", "front_right": "front_right_camera_paths"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--start", type=int, required=True, help="first NAVSIM frame index (inclusive)")
    ap.add_argument("--end", type=int, required=True, help="last NAVSIM frame index (inclusive)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--img_w", type=int, default=960)
    args = ap.parse_args()
    od = args.out_dir
    os.makedirs(f"{od}/frames", exist_ok=True); os.makedirs(f"{od}/inputs", exist_ok=True)

    frames = pickle.load(open(f"{S}/navsim_logs/{args.log}.pkl", "rb"))
    f2i = {os.path.basename(s["cams"]["CAM_F0"]["data_path"]): i for i, s in enumerate(frames)}
    scenes = {}
    for f in glob.glob(f"{S}/scenes_nocot/*.json"):
        j = json.load(open(f))
        fr = j["front_camera_paths"]; fr = eval(fr) if isinstance(fr, str) else fr
        if args.log not in fr[0]:
            continue
        fi = f2i.get(os.path.basename(fr[-1]))
        if fi is not None:
            scenes[fi] = j
    sel = [i for i in range(args.start, args.end + 1) if i in scenes]
    missing = [i for i in range(args.start, args.end + 1) if i not in scenes]
    print(f"log {args.log}: {len(sel)} decisions in [{args.start},{args.end}], missing frames {missing}")
    assert sel

    p0 = np.array(frames[sel[0]]["ego2global_translation"], dtype=np.float64)
    def yaw_of(fr):
        q = np.array(fr["ego2global_rotation"], dtype=np.float64)
        w, x, y, z = q
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    yaw0 = yaw_of(frames[sel[0]])
    c, s = math.cos(-yaw0), math.sin(-yaw0)
    course, decs = [], []
    for k, fi in enumerate(sel):
        p = np.array(frames[fi]["ego2global_translation"], dtype=np.float64) - p0
        course.append([float(c * p[0] - s * p[1]), float(s * p[0] + c * p[1]), 0.0])
        j = scenes[fi]
        ev = lambda v: (eval(v) if isinstance(v, str) else v)
        st = {"k": k, "navsim_frame": fi, "token": j["token"], "timestamp": int(frames[fi]["timestamp"]),
              "instruction": j["instruction"], "velocity": ev(j["velocity"]), "acceleration": ev(j["acceleration"]),
              "gt_trajectory": ev(j["gt_trajectory"]), "his_trajectory": ev(j["his_trajectory"]), "yaw": yaw_of(frames[fi]) - yaw0}
        decs.append(st)
        kd = f"{od}/inputs/k{k:02d}"; os.makedirs(kd, exist_ok=True)
        for cam, key in CAMS.items():
            paths = ev(j[key])
            assert len(paths) == 4, (cam, len(paths))
            for t, p_ in enumerate(paths):
                rel = p_.split("sensor_blobs/")[-1]
                rel = rel.split("/", 1)[1] if rel.startswith("test/") else rel
                src = f"{S}/sensor_blobs/{rel}"
                dst = f"{kd}/{cam}_t{t}.jpg"
                if not os.path.exists(dst):
                    shutil.copyfile(src, dst)
        json.dump(st, open(f"{kd}/state.json", "w"))
        im = Image.open(f"{kd}/front_t3.jpg").convert("RGB")
        im.resize((args.img_w, int(round(im.height * args.img_w / im.width)))).save(f"{od}/frames/f{k:03d}.jpg", quality=88)
    meta = {"cid": f"{args.log}_{args.start}_{args.end}", "log": args.log, "n": len(sel), "xyz": course, "fps": 2,
            "frames_per_decision": 1, "target": "autovla", "decisions": decs}
    json.dump(meta, open(f"{od}/meta.json", "w"))
    print(f"PACK_DONE {od} n={len(sel)} course_len={np.hypot(*np.diff(np.array(course)[:, :2], axis=0).T).sum():.1f} m")

if __name__ == "__main__":
    main()
