from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
from alpamayo_r1 import helper
from alpamayo_r1.models.dflash_draft import (
    build_dflash_draft_for_qwen3vl,
    vlm_spec_generate,
    vlm_spec_generate_3d,
    vlm_spec_generate_multistep,
    vlm_spec_generate_first_ar,
    load_draft_checkpoint,
)

DEFAULT_STOP_TOKENS = [155681, 151645]

@torch.inference_mode()

class _FirstFwd:
    def __init__(self, module):
        self.m = module; self.t = None
    def __enter__(self):
        def h(mod, i, o):
            if self.t is None:
                torch.cuda.synchronize(); self.t = time.perf_counter()
        self.h = self.m.register_forward_hook(h); return self
    def __exit__(self, *a):
        self.h.remove()

@torch.inference_mode()
def prefill_probe(target, inputs):
    kw = dict(input_ids=inputs["input_ids"], past_key_values=DynamicCache(),
              use_cache=True, return_dict=True)
    for k in ["pixel_values", "pixel_values_videos", "image_grid_thw",
              "video_grid_thw", "attention_mask"]:
        if inputs.get(k) is not None:
            kw[k] = inputs[k]
    torch.cuda.synchronize(); s = time.perf_counter()
    target(**kw)
    torch.cuda.synchronize()
    return time.perf_counter() - s

@torch.no_grad()
def ar_generate_multimodal(target, inputs, max_new_tokens, stop_token_ids):
    past = DynamicCache()
    prefill_kwargs = dict(
        input_ids=inputs["input_ids"],
        past_key_values=past,
        use_cache=True, return_dict=True,
    )
    for k in ["pixel_values", "pixel_values_videos", "image_grid_thw",
              "video_grid_thw", "attention_mask"]:
        if inputs.get(k) is not None:
            prefill_kwargs[k] = inputs[k]

    prefill_len = inputs["input_ids"].shape[1]
    out = target(**prefill_kwargs)
    next_tok = out.logits[:, -1:, :].argmax(dim=-1)
    generated = next_tok
    if next_tok.item() in stop_token_ids:
        return generated

    for step in range(max_new_tokens - 1):
        cache_position = torch.tensor([prefill_len + step + 1], device=generated.device)
        out = target(input_ids=next_tok, past_key_values=past,
                     cache_position=cache_position,
                     use_cache=True, return_dict=True)
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        generated = torch.cat([generated, next_tok], dim=1)
        if next_tok.item() in stop_token_ids:
            break
    return generated

def build_inputs(clip_path, processor, device):
    clip = torch.load(clip_path, weights_only=False)
    if "prompt_input_ids" in clip:
        out = {"input_ids": clip["prompt_input_ids"].to(device)}
        if out["input_ids"].dim() == 1:
            out["input_ids"] = out["input_ids"].unsqueeze(0)
        out["attention_mask"] = torch.ones_like(out["input_ids"], device=device)
        if "pixel_values" in clip:
            out["pixel_values"] = clip["pixel_values"].to(torch.bfloat16).to(device)
        if "image_grid_thw" in clip:
            out["image_grid_thw"] = clip["image_grid_thw"].to(device)
        return out
    if "messages" not in clip:
        frames = clip["data"]["image_frames"]
        frames_flat = frames.flatten(0, 1)
        messages = helper.create_message(frames_flat)
    else:
        messages = clip["messages"]
    prompt_messages = []
    for m in messages:
        if m["role"] == "assistant":
            break
        prompt_messages.append(m)
    inputs = processor.apply_chat_template(
        prompt_messages, tokenize=True,
        add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    )
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}

def bucket_accept(acc_per_iter, block_size):
    hist = [0] * (block_size + 1)
    for a in acc_per_iter:
        a_clamped = min(max(a, 1), block_size)
        hist[a_clamped] += 1
    return hist

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_path", required=True)
    ap.add_argument("--draft_path", required=True)
    ap.add_argument("--clips_dir", required=True)
    ap.add_argument("--offset", type=int, default=9000)
    ap.add_argument("--num_clips", type=int, default=50)
    ap.add_argument("--uuids_file", type=str, default=None,
                    help="JSON list of clip UUIDs to evaluate. When set, --offset/--num_clips are ignored.")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--num_draft_layers", type=int, default=3)
    ap.add_argument("--block_size", type=int, default=8)
    ap.add_argument("--mask_token_id", type=int, default=151662)
    ap.add_argument("--stop_token_ids", type=int, nargs="+", default=DEFAULT_STOP_TOKENS)
    ap.add_argument("--use_mrope_draft", action="store_true",
                    help="Build an M-RoPE draft (must match training).")
    ap.add_argument("--use_mrope3d_draft", action="store_true",
                    help="Build a 3D M-RoPE draft (DFlashDraftMRoPE3DModel) and "
                         "use vlm_spec_generate_3d with true 3D position_ids derived "
                         "from target's get_rope_index. Must match training.")
    ap.add_argument("--num_target_features", type=int, default=None,
                    help="v6: number of target hidden features fed to the draft. "
                         "If set, target_layer_ids is built via "
                         "build_target_layer_ids(num_target_layers, num_target_features). "
                         "Must match the value used at training time. Default None "
                         "uses num_draft_layers (legacy v2 behaviour).")
    ap.add_argument("--refinement_steps", type=int, default=1,
                    help="If >1, use vlm_spec_generate_multistep with the reveal "
                         "schedule of this many steps. T=1 is identical to single-step.")
    ap.add_argument("--refinement_schedule", type=str, default="cosine",
                    choices=["cosine", "linear"],
                    help="Reveal schedule shape. 'linear' = DDIM-uniform "
                         "(matches v7 discrete-training mask states at T=4: 15→11→8→4→0).")
    ap.add_argument("--lock_pos1", action="store_true",
                    help="During multistep refinement, never reveal block position 1 "
                         "until the final step. Matches v7 varB's --always_mask_pos1 "
                         "training distribution.")
    ap.add_argument("--first_ar", action="store_true",
                    help="Use vlm_spec_generate_first_ar: 1-token target-AR step "
                         "before each spec iteration to bypass the hard pos-1 "
                         "rejection. Mutually exclusive with --refinement_steps>1 "
                         "and --use_mrope3d_draft.")
    ap.add_argument("--output_json", type=str, default=None)
    args = ap.parse_args()

    device = "cuda"

    print(f"Loading target ...")
    model = AlpamayoR1.from_pretrained(args.target_path, dtype=torch.bfloat16)
    target = model.vlm.to(device).eval()
    tokenizer = model.tokenizer
    processor = helper.get_processor(tokenizer)

    print(f"Loading draft ...")
    ckpt = load_draft_checkpoint(args.draft_path, map_location=device)
    if ckpt["mask_token_id"] is None:
        print(f"  WARNING: legacy plain state_dict. Using CLI --mask_token_id={args.mask_token_id}.")
    mask_id = ckpt["mask_token_id"] if ckpt["mask_token_id"] is not None else args.mask_token_id
    num_layers = ckpt["num_draft_layers"] if ckpt["num_draft_layers"] is not None else args.num_draft_layers
    bsz = ckpt["block_size"] if ckpt["block_size"] is not None else args.block_size
    print(f"  mask_token_id={mask_id}  num_draft_layers={num_layers}  block_size={bsz}")

    if args.use_mrope3d_draft and args.use_mrope_draft:
        raise ValueError("--use_mrope3d_draft and --use_mrope_draft are mutually exclusive.")
    tlids_v6 = None
    if args.num_target_features is not None:
        from alpamayo_r1.models.dflash_draft import build_target_layer_ids as _btli
        _n_target = target.config.get_text_config().num_hidden_layers
        tlids_v6 = _btli(_n_target, args.num_target_features)
        print(f"  num_target_features={args.num_target_features} -> target_layer_ids={tlids_v6}")
    if args.use_mrope3d_draft:
        from alpamayo_r1.models.dflash_draft_mrope import build_dflash_draft_mrope3d_for_qwen3vl
        draft = build_dflash_draft_mrope3d_for_qwen3vl(
            target, num_draft_layers=num_layers,
            block_size=bsz, mask_token_id=mask_id,
            target_layer_ids=tlids_v6,
        ).to(torch.bfloat16).to(device).eval()
    elif args.use_mrope_draft:
        from alpamayo_r1.models.dflash_draft_mrope import build_dflash_draft_mrope_for_qwen3vl
        draft = build_dflash_draft_mrope_for_qwen3vl(
            target, num_draft_layers=num_layers,
            block_size=bsz, mask_token_id=mask_id,
            target_layer_ids=tlids_v6,
        ).to(torch.bfloat16).to(device).eval()
    else:
        draft = build_dflash_draft_for_qwen3vl(
            target, num_draft_layers=num_layers,
            block_size=bsz, mask_token_id=mask_id,
            target_layer_ids=tlids_v6,
        ).to(torch.bfloat16).to(device).eval()
    draft.load_state_dict(ckpt["state_dict"], strict=False)
    if args.first_ar:
        if args.refinement_steps > 1 or args.use_mrope3d_draft:
            raise ValueError("--first_ar is mutually exclusive with --refinement_steps>1 "
                             "and --use_mrope3d_draft.")
        spec_fn = vlm_spec_generate_first_ar
        extra_kwargs = {}
        print(f"  first_ar=True (1-token target-AR before each spec iter)")
    elif args.refinement_steps > 1:
        if args.use_mrope3d_draft:
            raise ValueError("--refinement_steps>1 is implemented only for the 1D-RoPE "
                             "vlm_spec_generate path, not vlm_spec_generate_3d.")
        spec_fn = vlm_spec_generate_multistep
        extra_kwargs = {
            "refinement_steps": args.refinement_steps,
            "refinement_schedule": args.refinement_schedule,
            "lock_pos1": args.lock_pos1,
        }
        print(f"  refinement_steps={args.refinement_steps} schedule={args.refinement_schedule} "
              f"lock_pos1={args.lock_pos1}")
    else:
        spec_fn = vlm_spec_generate_3d if args.use_mrope3d_draft else vlm_spec_generate
        extra_kwargs = {}

    all_clips = sorted(glob.glob(os.path.join(args.clips_dir, "*.pt")))
    if args.uuids_file:
        with open(args.uuids_file) as f:
            wanted = set(json.load(f))
        clips = [p for p in all_clips if Path(p).stem in wanted]
        print(f"Total clips on disk: {len(all_clips)}")
        print(f"Evaluating {len(clips)} clips from UUID file {args.uuids_file} ({len(wanted)} UUIDs requested)")
    else:
        clips = all_clips[args.offset:args.offset + args.num_clips]
        print(f"Total clips on disk: {len(all_clips)}")
        print(f"Evaluating clips [{args.offset}:{args.offset + args.num_clips}] -> {len(clips)}")

    per_clip = []
    ar_tok_total, ar_time_total = 0, 0.0
    sp_tok_total, sp_time_total = 0, 0.0
    all_iter_tokens = []
    pf_time_total = 0.0
    ar_pf_total = 0.0; sp_pf_total = 0.0
    warmed = False

    for i, cf in enumerate(clips):
        try:
            inputs = build_inputs(cf, processor, device)
        except Exception as e:
            print(f"  [{i+1}/{len(clips)}] SKIP {Path(cf).stem}: {type(e).__name__}: {e}")
            continue

        if not warmed:
            _ = ar_generate_multimodal(target, inputs, 4, args.stop_token_ids)
            _ = spec_fn(
                target, draft, inputs["input_ids"],
                pixel_values=inputs.get("pixel_values"),
                pixel_values_videos=inputs.get("pixel_values_videos"),
                image_grid_thw=inputs.get("image_grid_thw"),
                video_grid_thw=inputs.get("video_grid_thw"),
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=4, block_size=bsz,
                stop_token_ids=args.stop_token_ids,
                **extra_kwargs,
            )
            torch.cuda.synchronize()
            warmed = True

        torch.cuda.synchronize(); t0 = time.perf_counter()
        with _FirstFwd(target) as _ff:
            ar_ids = ar_generate_multimodal(target, inputs, args.max_new_tokens, args.stop_token_ids)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        ar_t = t1 - t0
        ar_pf = (_ff.t - t0) if _ff.t else 0.0
        ar_toks = ar_ids.shape[1]

        torch.cuda.synchronize(); t0 = time.perf_counter()
        with _FirstFwd(target) as _ff:
          sp = spec_fn(
            target, draft, inputs["input_ids"],
            pixel_values=inputs.get("pixel_values"),
            pixel_values_videos=inputs.get("pixel_values_videos"),
            image_grid_thw=inputs.get("image_grid_thw"),
            video_grid_thw=inputs.get("video_grid_thw"),
            attention_mask=inputs.get("attention_mask"),
            max_new_tokens=args.max_new_tokens, block_size=bsz,
            stop_token_ids=args.stop_token_ids,
            **extra_kwargs,
        )
        torch.cuda.synchronize(); t1 = time.perf_counter()
        sp_t = t1 - t0
        sp_pf = (_ff.t - t0) if _ff.t else 0.0
        ar_pf_total += ar_pf; sp_pf_total += sp_pf
        sp_toks = sp["num_output_tokens"]
        iter_tokens = sp.get("acceptance_lengths", [])
        pf_t = prefill_probe(target, inputs); pf_time_total += pf_t

        ar_tok_total += ar_toks; ar_time_total += ar_t
        sp_tok_total += sp_toks; sp_time_total += sp_t
        all_iter_tokens.extend(iter_tokens)

        per_clip.append({
            "clip": Path(cf).stem,
            "ar_tokens": int(ar_toks), "ar_time": ar_t, "ar_tps": ar_toks/ar_t,
            "sp_tokens": int(sp_toks), "sp_time": sp_t, "sp_tps": sp_toks/sp_t,
            "avg_iter_tokens": (sum(iter_tokens)/len(iter_tokens)) if iter_tokens else 0.0,
            "num_iterations": len(iter_tokens),
            "prefill_time": pf_t, "ar_prefill_hook": ar_pf, "sp_prefill_hook": sp_pf,
        })
        print(f"  [{i+1}/{len(clips)}] {Path(cf).stem}: "
              f"AR {ar_toks}t/{ar_t:.2f}s ({ar_toks/ar_t:.1f} tok/s) | "
              f"Spec {sp_toks}t/{sp_t:.2f}s ({sp_toks/sp_t:.1f} tok/s), "
              f"avg_iter_tokens={per_clip[-1]['avg_iter_tokens']:.2f}/{bsz}")

    print("\n" + "=" * 60)
    print("E2E SPEC DECODING — SUMMARY")
    print("=" * 60)
    ar_tps = ar_tok_total / max(ar_time_total, 1e-9)
    sp_tps = sp_tok_total / max(sp_time_total, 1e-9)
    avg_iter = sum(all_iter_tokens) / max(len(all_iter_tokens), 1)
    speedup = sp_tps / ar_tps if ar_tps > 0 else 0.0
    reasoning_speedup_probe = ((sp_tok_total / max(sp_time_total - pf_time_total, 1e-9)) /
                               (ar_tok_total / max(ar_time_total - pf_time_total, 1e-9))) if ar_tok_total else 0.0
    reasoning_speedup = ((sp_tok_total / max(sp_time_total - sp_pf_total, 1e-9)) /
                         (ar_tok_total / max(ar_time_total - ar_pf_total, 1e-9))) if ar_tok_total else 0.0
    print(f"  Prefill (hooked): AR {ar_pf_total:.2f}s  spec {sp_pf_total:.2f}s  |  probe-based reasoning speedup: {reasoning_speedup_probe:.3f}x")
    print(f"  Prefill total:     {pf_time_total:.2f}s  |  Reasoning-only speedup: {reasoning_speedup:.3f}x")
    print(f"  Clips evaluated:   {len(per_clip)}")
    print(f"  AR baseline:       {ar_tok_total:>5} tok / {ar_time_total:6.2f}s = {ar_tps:6.2f} tok/s")
    print(f"  Spec decoding:     {sp_tok_total:>5} tok / {sp_time_total:6.2f}s = {sp_tps:6.2f} tok/s")
    print(f"  Speedup:           {speedup:.2f}x")
    print(f"  Avg tokens/iter:   {avg_iter:.2f} / {bsz}  (accepted + 1 bonus; n_iter={len(all_iter_tokens)})")

    rej_hist = bucket_accept(all_iter_tokens, bsz)
    rej_total = sum(rej_hist[1:])
    print(f"\n  Rejection-position histogram ({rej_total} spec iterations):")
    for p in range(1, bsz + 1):
        tag = f"pos {p}" if p < bsz else f"full accept ({bsz - 1})"
        pct = 100.0 * rej_hist[p] / max(rej_total, 1)
        print(f"    {tag:<22s}: {rej_hist[p]:>5}  ({pct:5.1f}%)")

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump({
                "target_path": args.target_path,
                "draft_path": args.draft_path,
                "clips_dir": args.clips_dir,
                "offset": args.offset,
                "num_clips_evaluated": len(per_clip),
                "mask_token_id": mask_id,
                "block_size": bsz,
                "num_draft_layers": num_layers,
                "refinement_steps": args.refinement_steps,
                "ar_tokens_per_sec": ar_tps,
                "sp_tokens_per_sec": sp_tps,
                "speedup": speedup,
                "prefill_s_total": pf_time_total,
                "reasoning_speedup": reasoning_speedup,
                "reasoning_speedup_probe": reasoning_speedup_probe,
                "ar_prefill_hook_s_total": ar_pf_total, "sp_prefill_hook_s_total": sp_pf_total,
                "avg_iter_tokens": avg_iter,
                "num_iterations": len(all_iter_tokens),
                "rej_hist": rej_hist,
                "per_clip": per_clip,
            }, f, indent=2)
        print(f"\nJSON written to {args.output_json}")

if __name__ == "__main__":
    main()
