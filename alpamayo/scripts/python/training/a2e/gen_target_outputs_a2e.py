from __future__ import annotations

import argparse, io, json, math, os, random, sys, time, traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

ANCHOR_ID = 135084
IM_END_ID = 11

def nav_from_future(fut_xyz: np.ndarray, fut_rot: np.ndarray) -> str:
    if fut_xyz is None or len(fut_xyz) == 0:
        return "Continue straight"
    yaw = np.arctan2(fut_rot[:, 1, 0], fut_rot[:, 0, 0])
    yaw = np.unwrap(yaw)
    idx = np.nonzero(np.abs(yaw) > math.radians(25))[0]
    if len(idx) == 0:
        return "Continue straight"
    i0 = idx[0]
    onset = np.nonzero(np.abs(yaw[: i0 + 1]) > math.radians(10))[0]
    j = int(onset[0]) if len(onset) else int(i0)
    d = float(np.linalg.norm(np.diff(fut_xyz[: j + 1], axis=0), axis=1).sum()) if j > 0 else 0.0
    d = max(5, int(round(d / 5.0)) * 5)
    side = "left" if yaw[i0] > 0 else "right"
    return f"Turn {side} in {d}m"

class ClipDataset(Dataset):
    def __init__(self, clip_ids, t0_us, jpeg_width):
        self.clip_ids = clip_ids; self.t0_us = t0_us; self.jpeg_width = jpeg_width
        self._avdi = None

    def __len__(self):
        return len(self.clip_ids)

    def _get_avdi(self):
        if self._avdi is None:
            import physical_ai_av
            self._avdi = physical_ai_av.PhysicalAIAVDatasetInterface()
        return self._avdi

    def _future(self, avdi, clip_id):
        ego = avdi.get_clip_feature(clip_id, avdi.features.LABELS.EGOMOTION, maybe_stream=True)
        lo, hi = ego.time_range
        ts = self.t0_us + np.arange(0, 64 * 100_000 + 1, 100_000, dtype=np.int64)
        ok = (ts >= lo) & (ts <= hi)
        poses = ego(ts[ok])
        xyz = np.asarray(poses.pose.translation); rot = poses.pose.rotation
        R = rot.as_matrix()
        t0_inv = rot[0].inv()
        xyz_l = t0_inv.apply(xyz - xyz[0]); rot_l = (t0_inv * rot).as_matrix()
        fut_xyz = np.full((64, 3), np.nan, np.float32); fut_rot = np.full((64, 3, 3), np.nan, np.float32)
        n = len(xyz_l) - 1
        fut_xyz[:n] = xyz_l[1:]; fut_rot[:n] = rot_l[1:]
        return fut_xyz, fut_rot, n

    def __getitem__(self, i):
        clip_id = self.clip_ids[i]
        t0 = time.time()
        for attempt in range(6):
            try:
                avdi = self._get_avdi()
                from alpamayo2_edge.load_physical_aiavdataset import load_physical_aiavdataset
                fut_xyz, fut_rot, n_fut = self._future(avdi, clip_id)
                nav = nav_from_future(fut_xyz[:n_fut], fut_rot[:n_fut])
                data = load_physical_aiavdataset(clip_id, t0_us=self.t0_us, nav_text=nav, avdi=avdi)
                frames_jpeg = None
                if self.jpeg_width > 0:
                    from PIL import Image
                    frames_jpeg = []
                    for fr in data["image_frames"]:
                        im = Image.fromarray(fr[0].permute(1, 2, 0).numpy())
                        w, h = im.size
                        im = im.resize((self.jpeg_width, int(round(h * self.jpeg_width / w))), Image.BICUBIC)
                        b = io.BytesIO(); im.save(b, format="JPEG", quality=88)
                        frames_jpeg.append(torch.frombuffer(bytearray(b.getvalue()), dtype=torch.uint8))
                return {"clip_id": clip_id, "data": data, "fut_xyz": torch.from_numpy(fut_xyz),
                        "fut_rot": torch.from_numpy(fut_rot), "n_fut": n_fut, "frames_jpeg": frames_jpeg,
                        "load_s": time.time() - t0}
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                if "429" in msg and attempt < 5:
                    time.sleep(10 * (2 ** attempt) + random.uniform(0, 5)); continue
                return {"clip_id": clip_id, "error": msg, "tb": traceback.format_exc()[-1500:]}
        return {"clip_id": clip_id, "error": "retries exhausted"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--clip_ids_file", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--max_clips", type=int, default=None, help="cap on this shard's list")
    ap.add_argument("--t0_us", type=int, default=5_100_000)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--jpeg_width", type=int, default=640, help="0 disables JPEG frame storage")
    ap.add_argument("--time_budget_s", type=float, default=0, help="stop cleanly after this many seconds")
    ap.add_argument("--subshard", type=int, default=0); ap.add_argument("--num_subshards", type=int, default=1, help="split the REMAINING clips of this shard across extra workers")
    ap.add_argument("--reverse", action="store_true", help="process the shard's remaining clips in reverse order (second worker on the same shard)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    clip_ids = json.load(open(args.clip_ids_file))
    clip_ids = clip_ids[args.shard::args.num_shards]
    if args.max_clips:
        clip_ids = clip_ids[: args.max_clips]
    todo = [c for c in clip_ids if not (out_dir / f"{c}.pt").exists()]
    if args.num_subshards > 1: todo = todo[args.subshard::args.num_subshards]
    if args.reverse: todo = todo[::-1]
    print(f"[gen] shard {args.shard}/{args.num_shards}: {len(clip_ids)} clips, {len(todo)} to do", flush=True)
    if not todo:
        print("ALL_DONE"); return

    from alpamayo2_edge.checkpoint import load_model
    from alpamayo2_edge.helper import prepare_model_inputs, to_device
    from alpamayo2_edge.models.utils import fuse_traj_tokens
    from alpamayo2_edge.models.alpamayo2_edge import (
        MaskDiscreteTrajectoryLogitsProcessor, MaskTokenIdsLogitsProcessor)
    from transformers import LogitsProcessorList
    import copy

    device = "cuda"
    model, _info = load_model(args.model_path, device=device, dtype="bfloat16", attn_implementation="sdpa")
    model.eval()
    cfg = model.config
    processors = LogitsProcessorList([
        MaskDiscreteTrajectoryLogitsProcessor(cfg.traj_ids["history_id0"], cfg.history_vocab_size),
        MaskDiscreteTrajectoryLogitsProcessor(cfg.traj_ids["future_id0"], cfg.future_vocab_size),
        MaskTokenIdsLogitsProcessor([IM_END_ID]),
    ])
    gen_cfg = copy.deepcopy(model.vlm.generation_config)
    gen_cfg.do_sample = False; gen_cfg.num_beams = 1; gen_cfg.temperature = None; gen_cfg.top_p = None; gen_cfg.top_k = None
    gen_cfg.max_new_tokens = args.max_new_tokens
    gen_cfg.eos_token_id = [ANCHOR_ID]
    gen_cfg.pad_token_id = model.tokenizer.pad_token_id
    gen_cfg.return_dict_in_generate = True; gen_cfg.output_scores = True; gen_cfg.use_cache = True
    print(f"[gen] model loaded; traj_ids={cfg.traj_ids}", flush=True)

    ds = ClipDataset(todo, args.t0_us, args.jpeg_width)
    loader = DataLoader(ds, batch_size=None, shuffle=False, num_workers=args.workers,
                        prefetch_factor=2 if args.workers > 0 else None, persistent_workers=False)
    t_start = time.time(); n_ok = n_err = 0; lens = []
    for item in loader:
        cid = item["clip_id"]
        if "error" in item:
            n_err += 1
            print(f"[gen] ERR {cid}: {item['error']}", flush=True)
            if n_err <= 3: print(item.get("tb", ""), flush=True)
            continue
        try:
            data = item["data"]
            prepared = prepare_model_inputs(data, cfg, model.tokenizer)
            tok = prepared["tokenized_data"]
            hist = {k: prepared[k] for k in ("ego_history_xyz", "ego_history_rot")}
            fused = fuse_traj_tokens(model.history_traj_tokenizer, model.future_traj_tokenizer,
                                     tok["input_ids"], hist, cfg.traj_ids)
            tok = dict(tok); tok["input_ids"] = fused
            tok.setdefault("attention_mask", torch.ones_like(fused))
            tok_dev = to_device(tok, device=device)
            t_g = time.time()
            with torch.inference_mode():
                model.vlm.model.rope_deltas = None
                out = model.vlm.generate(**tok_dev, generation_config=gen_cfg, logits_processor=processors)
            seq = out.sequences[0].cpu()
            L = fused.shape[1]
            gen_ids = seq[L:]
            step_lp = []; first_topk = None
            for si, sc in enumerate(out.scores):
                lp = torch.log_softmax(sc[0].float(), -1)
                step_lp.append(float(lp[int(seq[L + si])]))
                if si == 0:
                    v, ix = lp.topk(10); first_topk = {"ids": ix.cpu().tolist(), "logprobs": v.cpu().tolist()}
            del out
            hit = (gen_ids == ANCHOR_ID).nonzero(as_tuple=True)[0]
            if hit.numel(): gen_ids = gen_ids[: int(hit[0]) + 1]
            gen_s = time.time() - t_g
            text = model.tokenizer.decode(gen_ids, skip_special_tokens=False)
            rec = {
                "clip_id": cid, "t0_us": args.t0_us, "nav_text": data["nav_text"][0],
                "prompt_input_ids": fused.cpu(), "prompt_len": int(L),
                "output_token_ids": gen_ids.clone(), "num_generated": int(gen_ids.numel()),
                "temperature": 0.0, "has_anchor": bool(hit.numel()),
                "step_logprobs": torch.tensor(step_lp[: int(gen_ids.numel())]), "first_step_top10": first_topk,
                "pixel_values": tok["pixel_values"].to(torch.bfloat16).cpu(),
                "image_grid_thw": tok["image_grid_thw"].cpu(),
                "mm_token_type_ids": tok["mm_token_type_ids"].to(torch.int8).cpu(),
                "cot_text": text,
                "ego_history_xyz": prepared["ego_history_xyz"].cpu(), "ego_history_rot": prepared["ego_history_rot"].cpu(),
                "ego_future_xyz": item["fut_xyz"], "ego_future_rot": item["fut_rot"], "n_future_valid": item["n_fut"],
                "camera_indices": data["camera_indices"], "absolute_timestamps": data["absolute_timestamps"],
                "frames_jpeg": item["frames_jpeg"], "jpeg_width": args.jpeg_width,
                "model_path": args.model_path,
            }
            tmp = out_dir / f".{cid}.pt.tmp"
            torch.save(rec, tmp); os.replace(tmp, out_dir / f"{cid}.pt")
            n_ok += 1; lens.append(int(gen_ids.numel()))
            if n_ok <= 5 or n_ok % 25 == 0:
                el = time.time() - t_start
                print(f"[gen] {n_ok} ok / {n_err} err | {el/ max(n_ok,1):.1f} s/clip | load {item['load_s']:.1f}s gen {gen_s:.1f}s "
                      f"| L={L} n_gen={gen_ids.numel()} p50={int(np.median(lens))} | nav='{data['nav_text'][0]}' | {text[:160]!r}", flush=True)
        except Exception as e:
            n_err += 1
            print(f"[gen] FAIL {cid}: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            if "out of memory" in str(e).lower(): torch.cuda.empty_cache()
        if args.time_budget_s and time.time() - t_start > args.time_budget_s:
            print("[gen] time budget reached, exiting cleanly", flush=True); break
    el = time.time() - t_start
    print(f"[gen] done: {n_ok} ok, {n_err} err in {el/60:.1f} min ({el/max(n_ok,1):.1f} s/clip); "
          f"len p50={int(np.median(lens)) if lens else -1} mean={np.mean(lens) if lens else -1:.1f}", flush=True)
    remaining = [c for c in clip_ids if not (out_dir / f"{c}.pt").exists()]
    print("ALL_DONE" if not remaining else f"REMAINING {len(remaining)}")

if __name__ == "__main__":
    main()
