import argparse, glob, json, os, re, sys, time
from pathlib import Path

import numpy as np
import torch
import einops
from PIL import Image
from transformers.cache_utils import DynamicCache

TRAJ_FUTURE_START = 155681
IM_END = 151645
STOP_IDS = [TRAJ_FUTURE_START, IM_END]
T_START = time.time()

def sync():
    torch.cuda.synchronize()

def setup_paths(code_root, target):
    code_root = Path(code_root)
    for sub in ("alpamayo_r1_src", "dflash_src", "alpamayo15_src"):
        p = str(code_root / sub)
        if p not in sys.path:
            sys.path.insert(0, p)

def load_pack_inputs(idir):
    files = sorted(glob.glob(os.path.join(idir, "cam*_t*.jpg")))
    groups = {}
    for f in files:
        m = re.match(r"cam(\d+)_.*_t(\d+)\.jpg$", os.path.basename(f))
        if not m:
            continue
        groups.setdefault(int(m.group(1)), {})[int(m.group(2))] = f
    cams = sorted(groups)
    frames = []
    for c in cams:
        ts = sorted(groups[c])
        imgs = [torch.from_numpy(np.asarray(Image.open(groups[c][t]).convert("RGB"))).permute(2, 0, 1)
                for t in ts]
        frames.append(torch.stack(imgs))
    frames = torch.stack(frames)
    return frames, torch.tensor(cams, dtype=torch.int64)

@torch.inference_mode()
def ar_generate(vlm, inputs, max_new_tokens):
    past = DynamicCache()
    kw = dict(input_ids=inputs["input_ids"], past_key_values=past, use_cache=True,
              return_dict=True, attention_mask=inputs.get("attention_mask"))
    for k in ("pixel_values", "image_grid_thw"):
        if inputs.get(k) is not None:
            kw[k] = inputs[k]
    plen = inputs["input_ids"].shape[1]
    sync(); t0 = time.perf_counter()
    out = vlm(**kw)
    tok = out.logits[:, -1:, :].argmax(dim=-1)
    gen = tok
    sync(); t1 = time.perf_counter()
    if tok.item() not in STOP_IDS:
        for step in range(max_new_tokens - 1):
            cp = torch.tensor([plen + step + 1], device=gen.device)
            out = vlm(input_ids=tok, past_key_values=past, cache_position=cp,
                      use_cache=True, return_dict=True)
            tok = out.logits[:, -1:, :].argmax(dim=-1)
            gen = torch.cat([gen, tok], dim=1)
            if tok.item() in STOP_IDS:
                break
    sync(); t2 = time.perf_counter()
    return gen, (t1 - t0) * 1000, (t2 - t1) * 1000

@torch.inference_mode()
def prefill_full(vlm, full_ids, pixel_values, image_grid_thw):
    past = DynamicCache()
    vlm(input_ids=full_ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw,
        past_key_values=past, use_cache=True, return_dict=True)
    return past, vlm.model.rope_deltas

@torch.inference_mode()
def run_diffusion(model, prompt_cache, rope_deltas, traj_pos, seed):
    device = rope_deltas.device
    B = traj_pos.shape[0]
    n_dt = model.action_space.get_action_space_dims()[0]
    prefill_len = prompt_cache.get_seq_length()
    position_ids = torch.arange(n_dt, device=device)
    position_ids = einops.repeat(position_ids, "l -> 3 b l", b=B).clone()
    offset = traj_pos + 1
    position_ids += (rope_deltas + offset[:, None]).to(position_ids.device)
    attn = torch.zeros((B, 1, n_dt, prefill_len + n_dt), dtype=torch.float32, device=device)
    for i in range(B):
        attn[i, :, :, offset[i]:-n_dt] = torch.finfo(attn.dtype).min
    fkw = {"is_causal": False} if getattr(model.config, "expert_non_causal_attention", False) else {}

    def step_fn(x, t):
        if prompt_cache.get_seq_length() > prefill_len:
            prompt_cache.crop(prefill_len)
        fte = model.action_in_proj(x, t)
        if fte.dim() == 2:
            fte = fte.view(x.shape[0], n_dt, -1)
        eo = model.expert(inputs_embeds=fte, position_ids=position_ids,
                          past_key_values=prompt_cache, attention_mask=attn,
                          use_cache=True, **fkw)
        prompt_cache.crop(prefill_len)
        lh = eo.last_hidden_state[:, -n_dt:]
        return model.action_out_proj(lh).view(-1, *model.action_space.get_action_space_dims())

    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        action = model.diffusion.sample(batch_size=B, step_fn=step_fn, device=device,
                                        return_all_steps=False)
    return action

class FirstForwardTimer:

    def __init__(self, module):
        self.module, self.t, self.h = module, None, None

    def __enter__(self):
        self.t = None
        self.h = self.module.register_forward_hook(self._hook)
        return self

    def _hook(self, m, i, o):
        if self.t is None:
            torch.cuda.synchronize(); self.t = time.perf_counter()

    def __exit__(self, *a):
        self.h.remove()

def decode_text(tokenizer, ids):
    return tokenizer.decode([t for t in ids if t < 155600]).strip()

def atomic_json(obj, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)

def load_target(args, device):
    if args.target == "r1":
        from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
        from alpamayo_r1 import helper
        from alpamayo_r1.config import AlpamayoR1Config
        cfg = AlpamayoR1Config.from_pretrained(args.target_path)
        if args.vlm_path:
            cfg.vlm_name_or_path = args.vlm_path
        cfg.attn_implementation = args.attn
        model = AlpamayoR1.from_pretrained(args.target_path, config=cfg, dtype=torch.bfloat16).to(device).eval()
        processor = helper.get_processor(model.tokenizer)

        def build_messages(frames, cam_idx):
            return helper.create_message(frames.flatten(0, 1))
    else:
        from alpamayo1_5.config import Alpamayo1_5Config
        Alpamayo1_5Config.has_no_defaults_at_init = True
        from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
        from alpamayo1_5 import helper
        if args.processor_path:
            helper.BASE_PROCESSOR_NAME = args.processor_path
        cfg = Alpamayo1_5Config.from_pretrained(args.target_path)
        if args.vlm_path:
            cfg.vlm_name_or_path = args.vlm_path
        cfg.attn_implementation = args.attn
        model = Alpamayo1_5.from_pretrained(args.target_path, config=cfg, dtype=torch.bfloat16,
                                            attn_implementation=args.attn).to(device).eval()
        processor = helper.get_processor(model.tokenizer)

        def build_messages(frames, cam_idx):
            return helper.create_message(frames.flatten(0, 1))
    return model, processor, build_messages

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["r1", "r15"], required=True)
    ap.add_argument("--code_root", required=True, help="dir with alpamayo_r1_src/ alpamayo15_src/ dflash_src/")
    ap.add_argument("--pack_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--target_path", required=True)
    ap.add_argument("--draft_path", required=True)
    ap.add_argument("--draft_tag", default="dflash_L4_b16_flatrope")
    ap.add_argument("--rope", choices=["1d", "3d"], default="1d",
                    help="draft positional scheme: 1d = FlatRoPE drafts (default), 3d = 3D M-RoPE drafts "
                         "(DFlashDraftMRoPE3DModel + vlm_spec_generate_3d, as in eval_spec_alpamayo15.py)")
    ap.add_argument("--vlm_path", default=None, help="VLM backbone dir/name (config+processor files only needed)")
    ap.add_argument("--processor_path", default=os.environ.get("PROCESSOR_PATH"))
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--num_draft_layers", type=int, default=4)
    ap.add_argument("--block_size", type=int, default=16)
    ap.add_argument("--num_target_features", type=int, default=5)
    ap.add_argument("--mask_token_id", type=int, default=151662)
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--max_decisions", type=int, default=None, help="limit decisions per scene (smoke)")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_diffusion", action="store_true")
    ap.add_argument("--repeat", type=int, default=1, help="timing repeats per decision (min taken)")
    ap.add_argument("--time_budget_s", type=float, default=1e9)
    ap.add_argument("--gpu_tag", default=None)
    args = ap.parse_args()

    setup_paths(args.code_root, args.target)
    from alpamayo_r1.models.dflash_draft import (
        build_dflash_draft_for_qwen3vl, vlm_spec_generate, vlm_spec_generate_3d, load_draft_checkpoint,
        build_target_layer_ids)
    from alpamayo_r1.models.dflash_draft_mrope import build_dflash_draft_mrope3d_for_qwen3vl

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_tag = args.gpu_tag or gpu_name.replace("NVIDIA ", "").replace(" ", "_")
    print(f"gpu={gpu_name} tag={gpu_tag} torch={torch.__version__} target={args.target}", flush=True)
    model, processor, build_messages = load_target(args, device)
    vlm = model.vlm
    print(f"[attn] vlm text attn impl = {vlm.config.get_text_config()._attn_implementation}", flush=True)
    tokenizer = model.tokenizer

    ck = load_draft_checkpoint(args.draft_path, map_location=device)
    mask_id = ck["mask_token_id"] if ck.get("mask_token_id") is not None else args.mask_token_id
    nl = ck["num_draft_layers"] if ck.get("num_draft_layers") is not None else args.num_draft_layers
    bsz = ck["block_size"] if ck.get("block_size") is not None else args.block_size
    n_target = vlm.config.get_text_config().num_hidden_layers
    tlids = build_target_layer_ids(n_target, args.num_target_features)
    build_fn = build_dflash_draft_mrope3d_for_qwen3vl if args.rope == "3d" else build_dflash_draft_for_qwen3vl
    spec_fn = vlm_spec_generate_3d if args.rope == "3d" else vlm_spec_generate
    draft = build_fn(vlm, num_draft_layers=nl, block_size=bsz,
                     mask_token_id=mask_id, target_layer_ids=tlids
                     ).to(torch.bfloat16).to(device).eval()
    missing, unexpected = draft.load_state_dict(ck["state_dict"], strict=False)
    print(f"[draft] {args.draft_path} rope={args.rope}\n[draft] L={nl} block={bsz} mask={mask_id} tlids={tlids} "
          f"load missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    assert len(missing) == 0, f"draft load missing={len(missing)} -> wrong ckpt format"
    free, total = torch.cuda.mem_get_info()
    print(f"[mem] allocated {torch.cuda.memory_allocated()/2**30:.1f} GiB, device total {total/2**30:.0f} GiB", flush=True)

    scenes = args.scenes or sorted(d for d in os.listdir(args.pack_dir)
                                   if os.path.exists(os.path.join(args.pack_dir, d, "meta.json")))
    print("scenes:", scenes, flush=True)
    warmed = False

    def history_tensors(rec):
        h = rec.get("gt_history_xyz")
        if h and all(v is not None for v in h):
            xyz = torch.tensor(h, dtype=torch.float32)
        else:
            xyz = torch.zeros(16, 3); xyz[:, 0] = torch.linspace(-7.5, 0.0, 16)
        d = torch.zeros_like(xyz); d[1:] = xyz[1:] - xyz[:-1]; d[0] = d[1]
        yaw = torch.atan2(d[:, 1], d[:, 0]); yaw[d.norm(dim=1) < 1e-3] = 0.0; yaw[-1] = 0.0
        c, s_ = torch.cos(yaw), torch.sin(yaw)
        rot = torch.zeros(16, 3, 3); rot[:, 0, 0] = c; rot[:, 0, 1] = -s_; rot[:, 1, 0] = s_; rot[:, 1, 1] = c; rot[:, 2, 2] = 1
        return xyz[None].to(device), rot[None].to(device)

    for sd in scenes:
        pdir = Path(args.pack_dir) / sd
        meta = json.load(open(pdir / "meta.json"))
        od = Path(args.out_dir) / sd
        od.mkdir(parents=True, exist_ok=True)
        if not (od / "meta.json").exists():
            json.dump(meta, open(od / "meta.json", "w"))
        dec_p = od / "decisions.json"
        decisions = json.load(open(dec_p)) if dec_p.exists() else {}
        kdirs = sorted(glob.glob(str(pdir / "inputs" / "k*")))
        ks = [int(os.path.basename(k)[1:]) for k in kdirs]
        if args.max_decisions:
            ks = ks[: args.max_decisions]
        ref = json.load(open(pdir / "decisions.json")) if (pdir / "decisions.json").exists() else {}

        def _done(k):
            return str(k) in decisions and "error" not in decisions[str(k)]
        if all(_done(k) for k in ks):
            print(f"skip done {sd}", flush=True); continue
        t_scene = time.time()
        for k in ks:
            if _done(k):
                continue
            if time.time() - T_START > args.time_budget_s:
                print(f"TIME_BUDGET reached before {sd} k={k}; exiting for resume", flush=True)
                return
            rec = {"k": k, "frame_idx": k * 4, "cid": meta.get("cid"), "gpu": gpu_name, "gpu_tag": gpu_tag,
                   "target": args.target, "draft": args.draft_tag, "rope": args.rope}
            r0 = ref.get(str(k), {})
            for kk in ("t_us", "gt_future_xyz", "gt_history_xyz", "gt_future_steps"):
                if kk in r0:
                    rec[kk] = r0[kk]
            try:
                frames, cam_idx = load_pack_inputs(pdir / "inputs" / f"k{k:02d}")
                messages = build_messages(frames, cam_idx)
                prompt = [m for m in messages if m["role"] != "assistant"]
                inputs = processor.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True,
                                                       return_dict=True, return_tensors="pt")
                inputs = {kk: (v.to(device) if torch.is_tensor(v) else v) for kk, v in inputs.items()}
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
                rec["prompt_tokens"] = int(inputs["input_ids"].shape[1])

                if not warmed:
                    for _ in range(2):
                        _ = ar_generate(vlm, inputs, 4)
                        _ = spec_fn(vlm, draft, inputs["input_ids"],
                                    pixel_values=inputs["pixel_values"],
                                    image_grid_thw=inputs["image_grid_thw"],
                                    attention_mask=inputs.get("attention_mask"),
                                    max_new_tokens=4, stop_token_ids=STOP_IDS, block_size=bsz)
                        if not args.no_diffusion:
                            wid = torch.cat([inputs["input_ids"],
                                             torch.tensor([[TRAJ_FUTURE_START]], device=device)], 1)
                            c, rd = prefill_full(vlm, wid, inputs["pixel_values"], inputs["image_grid_thw"])
                            _ = run_diffusion(model, c, rd, torch.tensor([wid.shape[1] - 1], device=device), args.seed)
                            del c
                    sync(); warmed = True

                best = None
                for rep in range(args.repeat):
                    ar_ids, prefill_ms, ar_body_ms = ar_generate(vlm, inputs, args.max_new_tokens)
                    with FirstForwardTimer(vlm) as ft:
                        sync(); t0 = time.perf_counter()
                        sp = spec_fn(vlm, draft, inputs["input_ids"],
                                     pixel_values=inputs["pixel_values"],
                                     image_grid_thw=inputs["image_grid_thw"],
                                     attention_mask=inputs.get("attention_mask"),
                                     max_new_tokens=args.max_new_tokens,
                                     stop_token_ids=STOP_IDS, block_size=bsz)
                        sync(); sp_total_ms = (time.perf_counter() - t0) * 1000
                    sp_prefill_ms = (ft.t - t0) * 1000 if ft.t else prefill_ms
                    if best is None or (prefill_ms + ar_body_ms + sp_total_ms) < best[0]:
                        best = (prefill_ms + ar_body_ms + sp_total_ms, ar_ids, prefill_ms, ar_body_ms, sp, sp_total_ms, sp_prefill_ms)
                _, ar_ids, prefill_ms, ar_body_ms, sp, sp_total_ms, sp_prefill_ms = best
                ar_tok = ar_ids[0].tolist()
                sp_tok = sp["output_ids"][0, sp["num_input_tokens"]:].tolist()
                acc = [int(a) for a in sp["acceptance_lengths"]]

                diff_ms = 0.0
                pred_xyz = None
                if not args.no_diffusion:
                    gen_for_traj = list(ar_tok)
                    if TRAJ_FUTURE_START not in gen_for_traj:
                        gen_for_traj.append(TRAJ_FUTURE_START)
                    else:
                        gen_for_traj = gen_for_traj[:gen_for_traj.index(TRAJ_FUTURE_START) + 1]
                    full_ids = torch.cat([inputs["input_ids"], torch.tensor([gen_for_traj], device=device)], 1)
                    traj_pos = torch.tensor([full_ids.shape[1] - 1], device=device)
                    cache, rd = prefill_full(vlm, full_ids, inputs["pixel_values"], inputs["image_grid_thw"])
                    sync(); t0 = time.perf_counter()
                    action = run_diffusion(model, cache, rd, traj_pos, args.seed)
                    sync(); diff_ms = (time.perf_counter() - t0) * 1000
                    del cache
                    hx, hr = history_tensors(rec)
                    pred_xyz, _ = model.action_space.action_to_traj(action.float(), hx, hr)
                    pred_xyz = pred_xyz[0].cpu().numpy().tolist()

                sp_reason_ms = max(0.0, sp_total_ms - sp_prefill_ms)
                rec.update({
                    "sp_prefill_ms": sp_prefill_ms,
                    "coc_ar": decode_text(tokenizer, ar_tok), "coc_sp": decode_text(tokenizer, sp_tok),
                    "tokens_ar": ar_tok, "tokens_sp": sp_tok, "same_text": ar_tok == sp_tok,
                    "n_tokens_ar": len(ar_tok), "n_tokens_sp": len(sp_tok),
                    "prefill_ms": prefill_ms, "ar_reason_ms": ar_body_ms, "ar_total_ms": prefill_ms + ar_body_ms,
                    "sp_total_ms": sp_total_ms, "sp_reason_ms": sp_reason_ms,
                    "acceptance_lengths": acc, "n_iters": len(acc),
                    "avg_accept": (sum(acc) / len(acc)) if acc else 0.0,
                    "diffusion_ms": diff_ms,
                    "e2e_ar_ms": prefill_ms + ar_body_ms + diff_ms,
                    "e2e_sp_ms": sp_total_ms + diff_ms,
                    "speedup_reason": ar_body_ms / max(sp_reason_ms, 1e-6),
                    "speedup_e2e": (prefill_ms + ar_body_ms + diff_ms) / max(sp_total_ms + diff_ms, 1e-6),
                    "pred_xyz": pred_xyz,
                    "camera_indices": cam_idx.tolist(),
                })
                print(f"  {sd} k={k:02d} pre={prefill_ms:.0f} ar={ar_body_ms:.0f} sp={sp_reason_ms:.0f} "
                      f"diff={diff_ms:.0f} e2e {rec['e2e_ar_ms']:.0f}->{rec['e2e_sp_ms']:.0f}ms "
                      f"({rec['speedup_e2e']:.2f}x, reason {rec['speedup_reason']:.1f}x, acc {rec['avg_accept']:.1f}/{bsz}, "
                      f"same={rec['same_text']}) | {rec['coc_ar'][:70]}", flush=True)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"  {sd} k={k} FAIL {type(e).__name__}: {str(e)[:160]}", flush=True)
                rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                if not warmed:
                    raise
            decisions[str(k)] = rec
            atomic_json(decisions, dec_p)

        ok = [r for r in decisions.values() if "error" not in r]
        if ok:
            summ = {kk: float(np.mean([r[kk] for r in ok])) for kk in
                    ("prefill_ms", "ar_reason_ms", "sp_reason_ms", "diffusion_ms", "e2e_ar_ms", "e2e_sp_ms",
                     "speedup_reason", "speedup_e2e", "avg_accept", "n_tokens_ar")}
            summ["speedup_reason_ratio_of_means"] = summ["ar_reason_ms"] / max(summ["sp_reason_ms"], 1e-6)
            summ["speedup_e2e_ratio_of_means"] = summ["e2e_ar_ms"] / max(summ["e2e_sp_ms"], 1e-6)
            summ.update({"cid": meta.get("cid"), "n_decisions": len(ok), "n_failed": len(decisions) - len(ok),
                         "same_text_frac": float(np.mean([r["same_text"] for r in ok])),
                         "gpu": gpu_name, "gpu_tag": gpu_tag, "target": args.target, "draft": args.draft_tag, "rope": args.rope,
                         "torch": torch.__version__, "complete": len(ok) == len(ks)})
            atomic_json(summ, od / "summary.json")
        print(f"SCENE_DONE {sd} ({len(decisions)}/{len(ks)} decisions, {time.time()-t_scene:.0f}s)", flush=True)
    print("ALL_SCENES_DONE", flush=True)

if __name__ == "__main__":
    main()
