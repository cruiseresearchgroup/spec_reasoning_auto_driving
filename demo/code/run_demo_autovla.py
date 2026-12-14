import argparse, glob, json, os, re, sys, time
from pathlib import Path

import numpy as np
import torch

COMPLEX_OPENER = "<think>\nThis is a complex scenario requiring additional reasoning.\n"
EOS = 151645
T_START = time.time()

def sync():
    torch.cuda.synchronize()

def build_messages(kd, st):
    sys_text = ("You are an Advanced Driver Assistance and Full Self-Driving System. "
                "You will receive visual observations from the ego vehicle's cameras and dynamic information about the vehicle's current state. "
                "Your task is to predict the optimal driving action for the next five seconds.\n\n"
                "First, carefully analyze the surrounding environment by considering traffic lights, the movements of other vehicles and pedestrians, lane markings, and any other relevant factors.\n\n"
                "If necessary, use step-by-step reasoning (Chain-of-Thought) to arrive at the best driving action. Otherwise, you may directly predict the final driving action.\n\n"
                "Present the final action clearly after your reasoning steps.")
    v = st["velocity"]; a = st["acceleration"]
    velocity = float(np.hypot(v[0], v[1])) if isinstance(v, (list, tuple)) else float(v)
    acceleration = float(np.hypot(a[0], a[1])) if isinstance(a, (list, tuple)) else float(a)
    instruction = st["instruction"].lower()
    vid = lambda cam: {"type": "video", "min_pixels": 28 * 28 * 128, "max_pixels": 28 * 28 * 128,
                       "video": [f"file://{kd}/{cam}_t{t}.jpg" for t in range(4)]}
    user = [
        {"type": "text", "text": "The autonomous vehicle is equipped with three cameras mounted at the front, left, and right, enabling a comprehensive perception of the surrounding environment."},
        {"type": "text", "text": "The first video presents the front view of the vehicle, comprising four sequential frames sampled at 2 Hz."},
        vid("front"),
        {"type": "text", "text": "The second video presents the front-left view of the vehicle, comprising four sequential frames sampled at 2 Hz."},
        vid("front_left"),
        {"type": "text", "text": "The third video presents the front-right view of the vehicle, comprising four sequential frames sampled at 2 Hz."},
        vid("front_right"),
        {"type": "text", "text": (f"The current velocity of the vehicle is {velocity:.3f} m/s, and the current acceleration is {acceleration:.3f} m/s². "
                                  f"The driving instruction is: {instruction}. Based on this information, plan the action trajectory for the autonomous vehicle over the next five seconds.")},
    ]
    return [{"role": "system", "content": [{"type": "text", "text": sys_text}]}, {"role": "user", "content": user}]

def load_target(args, device):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from models.action_tokenizer import ActionTokenizer
    from speculative_decoding.autovla_compat import _remap_key_4_49_to_4_57
    vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.base_model, dtype=torch.bfloat16, attn_implementation=args.attn)
    processor = AutoProcessor.from_pretrained(args.base_model)
    model_cfg = {"tokens": {"action_start_id": 151665}, "codebook_cache_path": args.codebook}
    atok = ActionTokenizer(processor.tokenizer, model_cfg)
    vlm.resize_token_embeddings(len(processor.tokenizer))
    raw = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = raw["state_dict"] if "state_dict" in raw else raw
    new_layout = any(k.startswith("model.language_model.") for k in vlm.state_dict())
    out = {}
    for k, v in sd.items():
        if new_layout:
            k = _remap_key_4_49_to_4_57(k)
        if k.startswith("autovla.vlm."):
            out[k[len("autovla.vlm."):]] = v
    res = vlm.load_state_dict(out, strict=False)
    applied = len(set(out) & set(vlm.state_dict().keys()))
    print(f"[ckpt] applied={applied}/{len(out)} missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)} "
          f"first_missing={res.missing_keys[:2]} first_unexpected={res.unexpected_keys[:2]}", flush=True)
    assert len(res.unexpected_keys) == 0 and applied >= len(out) - 2, "checkpoint key remap failed"
    vlm = vlm.to(device).eval()
    for p in vlm.parameters():
        p.requires_grad = False
    return vlm, processor, atok

@torch.no_grad()
def ar_generate_cp(vlm, input_ids, visual_kwargs, max_new_tokens=512, eos_id=EOS):
    from transformers import DynamicCache
    past = DynamicCache()
    out = vlm(input_ids=input_ids, past_key_values=past, use_cache=True, return_dict=True, **visual_kwargs)
    plen = input_ids.shape[1]
    tok = out.logits[:, -1:, :].argmax(dim=-1)
    gen = [tok.item()]
    for step in range(max_new_tokens - 1):
        if gen[-1] == eos_id:
            break
        cp = torch.tensor([plen + step + 1], device=input_ids.device)
        out = vlm(input_ids=tok, past_key_values=past, cache_position=cp, use_cache=True, return_dict=True)
        tok = out.logits[:, -1:, :].argmax(dim=-1)
        gen.append(tok.item())
    return torch.tensor(gen, device=input_ids.device)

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

def atomic_json(obj, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code_root", required=True)
    ap.add_argument("--pack_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--base_model", required=True, help="Qwen2.5-VL-3B-Instruct dir")
    ap.add_argument("--ckpt", required=True, help="AutoVLA_PDMS_89.ckpt")
    ap.add_argument("--draft_path", required=True)
    ap.add_argument("--draft_tag", default="dflash_L3_b8_flatrope_sft_e8")
    ap.add_argument("--codebook", default=None)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--num_draft_layers", type=int, default=3)
    ap.add_argument("--block_size", type=int, default=8)
    ap.add_argument("--mask_token_id", type=int, default=151662)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--max_decisions", type=int, default=None)
    ap.add_argument("--no_seed_opener", action="store_true", help="do not seed the complex-CoT opener")
    ap.add_argument("--time_budget_s", type=float, default=1e9)
    ap.add_argument("--gpu_tag", default=None)
    args = ap.parse_args()
    src = str(Path(args.code_root) / "autovla_src")
    sys.path.insert(0, src)
    args.codebook = args.codebook or f"{src}/codebook_cache/agent_vocab.pkl"
    from qwen_vl_utils import process_vision_info
    from speculative_decoding.dflash_qwen25vl import build_dflash_draft, load_draft_checkpoint
    from speculative_decoding.eval_e2e_speedup import autoregressive_generate, vlm_spec_generate

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_tag = args.gpu_tag or gpu_name.replace("NVIDIA ", "").replace(" ", "_")
    print(f"gpu={gpu_name} tag={gpu_tag} torch={torch.__version__}", flush=True)
    vlm, processor, atok = load_target(args, device)
    print(f"[attn] {vlm.config.get_text_config()._attn_implementation}", flush=True)
    draft = build_dflash_draft(vlm, num_draft_layers=args.num_draft_layers, block_size=args.block_size,
                               mask_token_id=args.mask_token_id, warm_start=False).to(torch.bfloat16).to(device)
    load_draft_checkpoint(draft, args.draft_path, device)
    draft.eval()
    for p in draft.parameters():
        p.requires_grad = False

    pack = Path(args.pack_dir)
    meta = json.load(open(pack / "meta.json"))
    od = Path(args.out_dir) / pack.name
    od.mkdir(parents=True, exist_ok=True)
    if not (od / "meta.json").exists():
        json.dump(meta, open(od / "meta.json", "w"))
    dec_p = od / "decisions.json"
    decisions = json.load(open(dec_p)) if dec_p.exists() else {}
    kdirs = sorted(glob.glob(str(pack / "inputs" / "k*")))
    if args.max_decisions:
        kdirs = kdirs[: args.max_decisions]
    warmed = False
    for kd in kdirs:
        k = int(os.path.basename(kd)[1:])
        if str(k) in decisions and "error" not in decisions[str(k)]:
            continue
        if time.time() - T_START > args.time_budget_s:
            print("TIME_BUDGET"); break
        st = json.load(open(f"{kd}/state.json"))
        rec = {"k": k, "frame_idx": k, "token": st["token"], "gpu": gpu_name, "gpu_tag": gpu_tag, "target": "autovla",
               "draft": args.draft_tag, "instruction": st["instruction"]}
        try:
            messages = build_messages(os.path.abspath(kd), st)
            image_inputs, video_inputs = process_vision_info(messages)
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, add_vision_id=True)
            if not args.no_seed_opener:
                text = text + COMPLEX_OPENER
            inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
            input_ids = inputs["input_ids"].to(device)
            visual_kwargs = {}
            for vkey in ["pixel_values_videos", "video_grid_thw"]:
                if inputs.get(vkey) is not None:
                    val = inputs[vkey]
                    if val.is_floating_point():
                        val = val.to(torch.bfloat16)
                    visual_kwargs[vkey] = val.to(device)
            rec["prompt_tokens"] = int(input_ids.shape[1])
            if not warmed:
                for _ in range(2):
                    ar_generate_cp(vlm, input_ids, visual_kwargs, max_new_tokens=4)
                    vlm_spec_generate(vlm, draft, input_ids, visual_kwargs, args.block_size, args.mask_token_id,
                                      max_new_tokens=4, stop_token_ids=[EOS])
                sync(); warmed = True
            with FirstForwardTimer(vlm) as ft:
                sync(); t0 = time.perf_counter()
                ar_out = ar_generate_cp(vlm, input_ids, visual_kwargs, max_new_tokens=args.max_new_tokens)
                sync(); ar_total_ms = (time.perf_counter() - t0) * 1000
            prefill_ms = (ft.t - t0) * 1000
            with FirstForwardTimer(vlm) as ft:
                sync(); t0 = time.perf_counter()
                sp = vlm_spec_generate(vlm, draft, input_ids, visual_kwargs, args.block_size, args.mask_token_id,
                                       max_new_tokens=args.max_new_tokens, stop_token_ids=[EOS])
                sync(); sp_total_ms = (time.perf_counter() - t0) * 1000
            sp_prefill_ms = (ft.t - t0) * 1000
            ar_tok = ar_out.tolist()
            sp_tok = sp["output_ids"][0, sp["num_input_tokens"]:].tolist()
            acc = [int(a) for a in sp["acceptance_lengths"]]
            text_ar = processor.tokenizer.decode(ar_tok, skip_special_tokens=False)
            text_sp = processor.tokenizer.decode(sp_tok, skip_special_tokens=False)

            def traj_of(toks):
                act = [t for t in toks if t >= 151665]
                if not act:
                    return None
                tr = atok.decode_token_ids_to_trajectory(torch.tensor(act))
                if tr is None or len(tr) == 0:
                    return None
                tr = tr[0].numpy() if torch.is_tensor(tr) else np.asarray(tr)
                return [[float(x), float(y), 0.0] for x, y, *_ in tr]

            def think_of(txt):
                m = re.search(r"<think>\n?(.*?)</think>", txt, re.S)
                body = m.group(1) if m else txt
                return " ".join(body.replace("This is a complex scenario requiring additional reasoning.", "").split())

            ar_reason = max(0.0, ar_total_ms - prefill_ms); sp_reason = max(0.0, sp_total_ms - sp_prefill_ms)
            rec.update({
                "sp_prefill_ms": sp_prefill_ms,
                "coc_ar": think_of(text_ar), "coc_sp": think_of(text_sp), "text_ar": text_ar, "text_sp": text_sp,
                "tokens_ar": ar_tok, "tokens_sp": sp_tok, "same_text": ar_tok == sp_tok,
                "n_tokens_ar": len(ar_tok), "n_tokens_sp": len(sp_tok),
                "prefill_ms": prefill_ms, "ar_reason_ms": ar_reason, "ar_total_ms": ar_total_ms,
                "sp_total_ms": sp_total_ms, "sp_reason_ms": sp_reason,
                "acceptance_lengths": acc, "n_iters": len(acc), "avg_accept": (sum(acc) / len(acc)) if acc else 0.0,
                "diffusion_ms": 0.0, "e2e_ar_ms": ar_total_ms, "e2e_sp_ms": sp_total_ms,
                "speedup_reason": ar_reason / max(sp_reason, 1e-6), "speedup_e2e": ar_total_ms / max(sp_total_ms, 1e-6),
                "pred_xyz": traj_of(ar_tok), "pred_xyz_sp": traj_of(sp_tok),
                "gt_trajectory": st.get("gt_trajectory"), "seeded_opener": not args.no_seed_opener,
            })
            print(f"  k={k:02d} pre={prefill_ms:.0f} ar={ar_reason:.0f} sp={sp_reason:.0f} e2e {ar_total_ms:.0f}->{sp_total_ms:.0f} "
                  f"({rec['speedup_e2e']:.2f}x, reason {rec['speedup_reason']:.1f}x, acc {rec['avg_accept']:.1f}/{args.block_size}, "
                  f"tok {len(ar_tok)}/{len(sp_tok)}, same={rec['same_text']}) | {rec['coc_ar'][:80]}", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            if not warmed:
                raise
        decisions[str(k)] = rec
        atomic_json(decisions, dec_p)
    ok = [r for r in decisions.values() if "error" not in r]
    if ok:
        summ = {kk: float(np.mean([r[kk] for r in ok])) for kk in
                ("prefill_ms", "ar_reason_ms", "sp_reason_ms", "e2e_ar_ms", "e2e_sp_ms", "speedup_reason", "speedup_e2e", "avg_accept", "n_tokens_ar")}
        summ["speedup_reason_ratio_of_means"] = summ["ar_reason_ms"] / max(summ["sp_reason_ms"], 1e-6)
        summ["speedup_e2e_ratio_of_means"] = summ["e2e_ar_ms"] / max(summ["e2e_sp_ms"], 1e-6)
        summ.update({"cid": meta["cid"], "n_decisions": len(ok), "gpu": gpu_name, "gpu_tag": gpu_tag, "target": "autovla",
                     "draft": args.draft_tag, "torch": torch.__version__, "same_text_frac": float(np.mean([r["same_text"] for r in ok]))})
        atomic_json(summ, od / "summary.json")
        print("SUMMARY", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summ.items()}))
    print("ALL_DONE")

if __name__ == "__main__":
    main()
