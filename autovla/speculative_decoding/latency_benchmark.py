from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from statistics import median

import torch
import yaml
import numpy as np
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speculative_decoding.autovla_compat import safe_load_pdms_state_dict
from speculative_decoding.dflash_qwen25vl import (
    build_dflash_draft,
    extract_context_feature,
    get_embed_and_head,
    load_draft_checkpoint,
)

EOS_IDS = (151645, 151643)
ACTION_START_ID = 151665

def _ev():
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    return ev

def _ms(a, b):
    torch.cuda.synchronize()
    return a.elapsed_time(b)

@torch.no_grad()
def ar_baseline_timed(vlm, input_ids, visual_kwargs, max_new_tokens=512):
    device = input_ids.device
    ev_start = _ev()

    prefill_kwargs = dict(input_ids=input_ids, use_cache=True, return_dict=True)
    prefill_kwargs.update(visual_kwargs)
    out = vlm(**prefill_kwargs)
    past_kv = out.past_key_values
    next_token = out.logits[:, -1:, :].argmax(dim=-1)
    ev_prefill = _ev()

    generated = [next_token.squeeze()]
    for _ in range(max_new_tokens - 1):
        out = vlm(input_ids=next_token, past_key_values=past_kv,
                  use_cache=True, return_dict=True)
        past_kv = out.past_key_values
        next_token = out.logits[:, -1:, :].argmax(dim=-1)
        generated.append(next_token.squeeze())
        if next_token.item() in EOS_IDS:
            break
    ev_body = _ev()

    gen_ids = torch.stack(generated)
    return gen_ids, {
        "prefill_ms": _ms(ev_start, ev_prefill),
        "body_ms": _ms(ev_prefill, ev_body),
        "total_ar_ms": _ms(ev_start, ev_body),
        "n_tokens_generated": len(generated),
    }

@torch.no_grad()
def spec_decode_timed(target, draft, input_ids, visual_kwargs,
                      block_size, mask_token_id, max_new_tokens=512):
    device = input_ids.device

    embed_tokens, lm_head = get_embed_and_head(target)
    draft_module = draft.module if hasattr(draft, "module") else draft
    draft_target_layer_ids = draft_module.target_layer_ids

    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens

    output_ids = torch.full((1, max_length + block_size), mask_token_id,
                            dtype=torch.long, device=device)
    output_ids[:, :num_input_tokens] = input_ids

    ev_start = _ev()

    past_kv_target = DynamicCache()
    past_kv_draft = DynamicCache()
    prefill_kwargs = dict(input_ids=input_ids, past_key_values=past_kv_target,
                          use_cache=True, output_hidden_states=True,
                          return_dict=True)
    prefill_kwargs.update(visual_kwargs)
    out = target(**prefill_kwargs)
    first_token = out.logits[:, -1:, :].argmax(dim=-1)
    output_ids[:, num_input_tokens:num_input_tokens + 1] = first_token
    target_hidden = extract_context_feature(out.hidden_states, draft_target_layer_ids)
    draft_position_ids = torch.arange(max_length + block_size, device=device,
                                      dtype=torch.long).unsqueeze(0)
    ev_prefill = _ev()

    n_accept = []
    start = num_input_tokens
    while start < max_length:
        block_output_ids = output_ids[:, start:start + block_size].clone()
        noise = embed_tokens(block_output_ids)

        draft_hidden = draft_module(
            target_hidden=target_hidden,
            noise_embedding=noise,
            position_ids=draft_position_ids[:, past_kv_draft.get_seq_length():start + block_size],
            past_key_values=past_kv_draft,
            use_cache=True,
        )
        draft_logits = lm_head(draft_hidden[:, -block_size + 1:, :])
        past_kv_draft.crop(start)
        block_output_ids[:, 1:] = draft_logits.argmax(dim=-1)

        target_cache_len = past_kv_target.get_seq_length()
        cache_pos = torch.arange(target_cache_len,
                                 target_cache_len + block_size,
                                 device=device, dtype=torch.long)
        rope_deltas = getattr(target.model, "rope_deltas", None)
        if rope_deltas is None:
            delta = torch.tensor([0], device=device)
        else:
            delta = rope_deltas.to(device).view(-1)
        base_pos = torch.arange(block_size, device=device, dtype=torch.long) + cache_pos[0]
        vision_positions = base_pos.view(1, 1, -1).expand(3, 1, -1) + delta.view(-1, 1, 1)
        text_positions = base_pos.view(1, 1, -1)
        import transformers
        if int(transformers.__version__.split('.')[1]) >= 57:
            pos_ids_verify = torch.cat([text_positions, vision_positions], dim=0)
        else:
            pos_ids_verify = vision_positions
        min_val = torch.finfo(torch.bfloat16).min
        attn_mask_4d = torch.zeros(1, 1, block_size, target_cache_len + block_size,
                                   device=device, dtype=torch.bfloat16)
        for i in range(block_size):
            attn_mask_4d[0, 0, i, target_cache_len + i + 1:] = min_val

        verify_out = target(
            input_ids=block_output_ids, past_key_values=past_kv_target,
            cache_position=cache_pos, position_ids=pos_ids_verify,
            attention_mask=attn_mask_4d, use_cache=True,
            output_hidden_states=True, return_dict=True,
        )
        posterior = verify_out.logits.argmax(dim=-1)
        acceptance = ((block_output_ids[:, 1:] == posterior[:, :-1])
                      .cumprod(dim=1).sum(dim=1)[0].item())
        output_ids[:, start:start + acceptance + 1] = block_output_ids[:, :acceptance + 1]
        output_ids[:, start + acceptance + 1] = posterior[:, acceptance]
        start += acceptance + 1
        past_kv_target.crop(target_cache_len + acceptance + 1)
        target_hidden = extract_context_feature(
            verify_out.hidden_states, draft_target_layer_ids,
        )[:, :acceptance + 1, :]
        n_accept.append(acceptance + 1)

        if any(sid in output_ids[0, num_input_tokens:start].tolist() for sid in EOS_IDS):
            break

    ev_body = _ev()

    generated = output_ids[0, num_input_tokens:start]
    return generated, {
        "prefill_ms": _ms(ev_start, ev_prefill),
        "body_ms": _ms(ev_prefill, ev_body),
        "total_spec_ms": _ms(ev_start, ev_body),
        "n_tokens_generated": int(generated.numel()),
        "n_blocks": len(n_accept),
        "avg_accept_per_block": float(np.mean(n_accept)) if n_accept else 0.0,
    }

def action_tokens_to_traj(gen_ids, action_tokenizer):
    action_ids = gen_ids[gen_ids >= ACTION_START_ID]
    if action_ids.numel() == 0:
        return None
    return action_tokenizer.decode_token_ids_to_trajectory(action_ids.cpu())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_path", required=True)
    ap.add_argument("--target_config", required=True)
    ap.add_argument("--draft_path", required=True)
    ap.add_argument("--target_outputs_dir", required=True)
    ap.add_argument("--num_draft_layers", type=int, default=3)
    ap.add_argument("--block_size", type=int, default=8)
    ap.add_argument("--mask_token_id", type=int, default=151662)
    ap.add_argument("--num_clips", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--eval_offset", type=int, default=18000)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--output_json", required=True)
    args = ap.parse_args()

    device = "cuda"
    print(f"Loading target from {args.target_path}...", flush=True)
    with open(args.target_config) as f:
        cfg = yaml.safe_load(f)
    from models.autovla import SFTAutoVLA
    tm = SFTAutoVLA(cfg)
    safe_load_pdms_state_dict(tm, args.target_path)
    vlm = tm.autovla.vlm.to(device).eval()
    action_tokenizer = tm.autovla.action_tokenizer

    print(f"Building draft (layers={args.num_draft_layers}, bs={args.block_size})...", flush=True)
    draft = build_dflash_draft(vlm, num_draft_layers=args.num_draft_layers,
                               block_size=args.block_size,
                               mask_token_id=args.mask_token_id, warm_start=False)
    draft = draft.to(torch.bfloat16).to(device)
    load_draft_checkpoint(draft, args.draft_path, device)
    draft.eval()

    files = sorted(glob.glob(f"{args.target_outputs_dir}/*.pt"))
    val_files = files[args.eval_offset:args.eval_offset + args.num_clips + args.warmup]
    print(f"Benchmarking {len(val_files)} clips ({args.warmup} warmup)", flush=True)

    per_clip = []
    for fi, fpath in enumerate(val_files):
        try:
            data = torch.load(fpath, map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"  skip: {e}", flush=True); continue
        input_ids = data["prompt_input_ids"].to(device)
        visual_kwargs = {}
        for vkey in ["pixel_values_videos", "video_grid_thw"]:
            if vkey in data and data[vkey] is not None:
                v = data[vkey].to(device)
                if v.is_floating_point():
                    v = v.to(torch.bfloat16)
                visual_kwargs[vkey] = v

        try:
            ar_ids, ar_t = ar_baseline_timed(vlm, input_ids, visual_kwargs, args.max_new_tokens)
        except Exception as e:
            print(f"  AR fail: {e}", flush=True); continue
        t0 = time.time()
        _ = action_tokens_to_traj(ar_ids, action_tokenizer)
        ar_t["traj_decode_ms"] = (time.time() - t0) * 1000

        try:
            sp_ids, sp_t = spec_decode_timed(vlm, draft, input_ids, visual_kwargs,
                                              args.block_size, args.mask_token_id,
                                              args.max_new_tokens)
        except Exception as e:
            print(f"  Spec fail: {e}", flush=True); continue
        t0 = time.time()
        _ = action_tokens_to_traj(sp_ids, action_tokenizer)
        sp_t["traj_decode_ms"] = (time.time() - t0) * 1000

        row = {"clip_idx": args.eval_offset + fi, "warmup": fi < args.warmup}
        for k, v in ar_t.items():
            row[f"ar_{k}"] = v
        for k, v in sp_t.items():
            row[f"sp_{k}"] = v
        row["ar_total_incl_traj_ms"] = ar_t["total_ar_ms"] + ar_t["traj_decode_ms"]
        row["sp_total_incl_traj_ms"] = sp_t["total_spec_ms"] + sp_t["traj_decode_ms"]
        row["speedup_body_only"] = ar_t["body_ms"] / max(1e-6, sp_t["body_ms"])
        row["speedup_e2e_incl_traj"] = row["ar_total_incl_traj_ms"] / max(1e-6, row["sp_total_incl_traj_ms"])
        per_clip.append(row)

        tag = "[warmup]" if row["warmup"] else "        "
        print(f"  {tag} [{fi+1}/{len(val_files)}]  "
              f"AR pre={ar_t['prefill_ms']:.0f}ms  body={ar_t['body_ms']:.0f}ms  "
              f"tok={ar_t['n_tokens_generated']}  |  "
              f"Spec pre={sp_t['prefill_ms']:.0f}ms  body={sp_t['body_ms']:.0f}ms  "
              f"blk={sp_t['n_blocks']} acc={sp_t['avg_accept_per_block']:.1f}  |  "
              f"speedup body {row['speedup_body_only']:.2f}x  "
              f"e2e {row['speedup_e2e_incl_traj']:.2f}x",
              flush=True)
        torch.cuda.empty_cache()

    measured = [r for r in per_clip if not r["warmup"]]
    def stats(vals):
        vals = [v for v in vals if v is not None]
        if not vals: return {}
        return {
            "n": len(vals),
            "mean": float(np.mean(vals)),
            "p50": float(np.percentile(vals, 50)),
            "p95": float(np.percentile(vals, 95)),
        }

    keys = [
        "ar_prefill_ms", "ar_body_ms", "ar_traj_decode_ms", "ar_total_incl_traj_ms",
        "sp_prefill_ms", "sp_body_ms", "sp_traj_decode_ms", "sp_total_incl_traj_ms",
        "speedup_body_only", "speedup_e2e_incl_traj",
    ]
    summary = {k: stats([r[k] for r in measured]) for k in keys}
    n = len(measured)

    print(f"\n=== BENCHMARK SUMMARY ({n} measured, {args.warmup} warmup discarded) ===")
    print(f"{'phase':<26} {'AR mean':>10} {'AR p50':>10} {'AR p95':>10} | "
          f"{'Spec mean':>10} {'Spec p50':>10} {'Spec p95':>10}")
    for ar_k, sp_k, name in [
        ("ar_prefill_ms", "sp_prefill_ms", "prefill (ms)"),
        ("ar_body_ms", "sp_body_ms", "body (ms)"),
        ("ar_traj_decode_ms", "sp_traj_decode_ms", "traj decode (ms)"),
        ("ar_total_incl_traj_ms", "sp_total_incl_traj_ms", "TOTAL e2e (ms)"),
    ]:
        a, s = summary[ar_k], summary[sp_k]
        print(f"{name:<26} {a['mean']:>10.1f} {a['p50']:>10.1f} {a['p95']:>10.1f} | "
              f"{s['mean']:>10.1f} {s['p50']:>10.1f} {s['p95']:>10.1f}")
    print()
    for k, name in [("speedup_body_only", "speedup body-only"),
                    ("speedup_e2e_incl_traj", "speedup e2e (incl traj)")]:
        s = summary[k]
        print(f"  {name:<28}: mean={s['mean']:.3f}x  p50={s['p50']:.3f}x  p95={s['p95']:.3f}x")

    with open(args.output_json, "w") as f:
        json.dump({"per_clip": per_clip, "summary": summary,
                   "n_warmup": args.warmup, "n_measured": n}, f, indent=2)

if __name__ == "__main__":
    main()
