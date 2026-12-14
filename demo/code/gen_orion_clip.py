import argparse, json, math, os, sys, time

import numpy as np
import torch
from PIL import Image

ROOT = "/path/to/workspace"
sys.path.insert(0, f"{ROOT}/code/alpamayo15_repo/scripts/python/training")
import generate_target_outputs_orion as G
from mmcv.utils import Config, load_checkpoint, wrap_fp16_model
from mmcv.models import build_model
from mmcv.datasets import build_dataset, build_dataloader

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("checkpoint")
    ap.add_argument("--folder", required=True, help="e.g. v1/HighwayCutIn_Town12_Route1029_Weather15")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--data_root", default=f"{ROOT}/data/bench2drive")
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=320)
    ap.add_argument("--img_w", type=int, default=960)
    args = ap.parse_args()
    od = args.out_dir
    os.makedirs(f"{od}/lm", exist_ok=True); os.makedirs(f"{od}/frames", exist_ok=True)

    cfg = Config.fromfile(args.config)
    dataset = build_dataset(cfg.data.test)
    keep = [i for i, inf in enumerate(dataset.data_infos) if inf["folder"] == args.folder]
    assert keep, f"folder {args.folder} not in {cfg.data.test.ann_file}"
    keep.sort(key=lambda i: int(dataset.data_infos[i]["frame_idx"]))
    if args.max_frames:
        keep = keep[: args.max_frames]
    infos = [dataset.data_infos[i] for i in keep]
    dataset.data_infos = infos
    dataset.flag = np.zeros(len(infos), dtype=np.int64)
    print(f"clip {args.folder}: {len(infos)} frames (frame_idx {infos[0]['frame_idx']}..{infos[-1]['frame_idx']})", flush=True)

    p0 = np.array(infos[0]["ego_translation"], dtype=np.float64); yaw0 = float(infos[0]["ego_yaw"])
    c, s = math.cos(-yaw0), math.sin(-yaw0)
    frames_meta, course = [], []
    for j, inf in enumerate(infos):
        p = np.array(inf["ego_translation"], dtype=np.float64) - p0
        x, y = c * p[0] - s * p[1], s * p[0] + c * p[1]
        course.append([float(x), float(y), float(p[2])])
        v = np.array(inf["ego_vel"], dtype=np.float64)
        frames_meta.append({"j": j, "frame_idx": int(inf["frame_idx"]), "yaw": float(inf["ego_yaw"]),
                            "speed": float(np.linalg.norm(v[:2])), "command_near": int(inf["command_near"]),
                            "front": inf["sensors"]["CAM_FRONT"]["data_path"]})
        src = os.path.join(args.data_root, inf["sensors"]["CAM_FRONT"]["data_path"])
        dst = f"{od}/frames/f{j:03d}.jpg"
        if not os.path.exists(dst):
            im = Image.open(src).convert("RGB")
            im.resize((args.img_w, int(round(im.height * args.img_w / im.width)))).save(dst, quality=88)
    meta = {"cid": args.folder, "n": len(infos), "xyz": course, "hz": 10, "frames": frames_meta,
            "yaw0": yaw0, "p0": p0.tolist(), "target": "orion"}
    json.dump(meta, open(f"{od}/meta.json", "w"))

    data_loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=2, dist=False, shuffle=False)
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, args.checkpoint, map_location="cpu")
    model = model.cuda().eval()
    from torch.nn import DataParallel
    model = DataParallel(model, device_ids=[0])
    recorder = G.RoundRecorder()
    core = model.module
    G.patch_generate(core.lm_head, recorder, args.max_new_tokens)
    tokenizer = core.tokenizer

    t0 = time.time(); done = 0
    with torch.no_grad():
        for j, data in enumerate(data_loader):
            out_p = f"{od}/lm/k{j:04d}.pt"
            if os.path.exists(out_p):
                recorder.flush(); continue
            model(data, return_loss=False)
            rec = recorder.flush()
            if not rec["rounds"]:
                print(f"[{j}] NO_ROUNDS", flush=True); continue
            rec["texts"] = [tokenizer.decode(r["output_ids"], skip_special_tokens=True) for r in rec["rounds"]]
            rec["j"] = j; rec["frame_idx"] = int(infos[j]["frame_idx"]); rec["folder"] = args.folder
            torch.save(rec, out_p); done += 1
            if j % 10 == 0:
                print(f"[{j}/{len(infos)}] rounds={len(rec['rounds'])} {time.time()-t0:.0f}s | {rec['texts'][-1][:90]!r}", flush=True)
    print(f"GEN_ORION_CLIP_DONE {args.folder} frames={len(infos)} saved={done} {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
