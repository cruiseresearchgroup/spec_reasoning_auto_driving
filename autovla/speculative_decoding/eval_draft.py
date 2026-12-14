from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speculative_decoding.dflash_qwen25vl import (
    DFlashDraftQwen25VL,
    build_dflash_draft,
    extract_context_feature,
    get_embed_and_head,
    load_draft_checkpoint,
)

@torch.no_grad()
def evaluate(target_vlm, draft, embed_tokens, lm_head,
             draft_target_layer_ids, files, block_size, mask_token_id,
             device, num_clips=50, split="val"):
    total_gt_match = 0
    total_positions = 0
    total_accept = 0.0
    total_blocks = 0
    total_clips = 0
    pos_accs = [0] * (block_size - 1)
    pos_counts = [0] * (block_size - 1)

    total_target_time = 0.0
    total_draft_time = 0.0
    total_output_tokens = 0

    for fi in range(min(num_clips, len(files))):
        try:
            data = torch.load(files[fi], weights_only=False)
        except Exception:
            continue

        prompt_ids = data["prompt_input_ids"].squeeze(0)
        output_ids = data["output_token_ids"]
        full_ids = torch.cat([prompt_ids, output_ids], dim=0).unsqueeze(0).to(device)
        prompt_len = data["prompt_len"]
        num_output = len(output_ids)

        target_kwargs = dict(
            input_ids=full_ids,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        for vkey in ["pixel_values_videos", "video_grid_thw"]:
            if vkey in data:
                val = data[vkey]
                if val.is_floating_point():
                    val = val.to(torch.bfloat16)
                target_kwargs[vkey] = val.to(device)

        torch.cuda.synchronize()
        t0 = time.time()
        target_out = target_vlm(**target_kwargs)
        torch.cuda.synchronize()
        total_target_time += time.time() - t0

        target_hidden = extract_context_feature(target_out.hidden_states, draft_target_layer_ids)
        seq_len = full_ids.shape[1]
        total_output_tokens += num_output

        output_start = prompt_len
        clip_blocks = 0
        clip_accept = 0

        for start in range(output_start, seq_len - block_size, block_size):
            end = start + block_size
            if end > seq_len:
                break

            block_ids = full_ids[:, start:end].clone()
            block_ids[:, 1:] = mask_token_id
            noise = embed_tokens(block_ids)
            ctx = target_hidden[:, :end, :]
            pos = torch.arange(ctx.shape[1] + block_size, device=device).unsqueeze(0)

            torch.cuda.synchronize()
            t1 = time.time()
            dh = draft(target_hidden=ctx, noise_embedding=noise, position_ids=pos)
            torch.cuda.synchronize()
            total_draft_time += time.time() - t1

            dl = lm_head(dh[:, -(block_size - 1):, :])
            dp = dl.argmax(dim=-1)
            gt = full_ids[0, start + 1:end]

            for k in range(block_size - 1):
                if start + k + 1 >= seq_len:
                    break
                pos_counts[k] += 1
                if dp[0, k].item() == gt[k].item():
                    total_gt_match += 1
                    pos_accs[k] += 1
                total_positions += 1

            acc = 0
            for k in range(block_size - 1):
                if start + k + 1 >= seq_len:
                    break
                if dp[0, k].item() == gt[k].item():
                    acc += 1
                else:
                    break
            clip_accept += acc
            clip_blocks += 1

        if clip_blocks > 0:
            total_accept += clip_accept / clip_blocks
            total_blocks += clip_blocks
            total_clips += 1

        if (fi + 1) % 10 == 0:
            acc_so_far = total_gt_match / max(total_positions, 1)
            avg_accept = total_accept / max(total_clips, 1)
            print(f"  [{fi+1}/{num_clips}] pos_acc={acc_so_far:.1%} "
                  f"avg_accept={avg_accept:.2f}/{block_size-1}")

    if total_positions == 0:
        print("No valid positions evaluated.")
        return

    overall_acc = total_gt_match / total_positions
    avg_accept = total_accept / max(total_clips, 1)

    avg_tokens_per_block = 1 + avg_accept
    if total_target_time > 0 and total_draft_time > 0:
        draft_overhead = total_draft_time / total_target_time
        estimated_speedup = avg_tokens_per_block / (1 + draft_overhead)
    else:
        estimated_speedup = avg_tokens_per_block

    print(f"\n{'='*60}")
    print(f"RESULTS — {split} ({total_clips} clips, block_size={block_size})")
    print(f"{'='*60}")
    print(f"  Overall position accuracy: {total_gt_match}/{total_positions} ({overall_acc:.1%})")
    print(f"  Avg acceptance length: {avg_accept:.2f} / {block_size - 1}")
    print(f"  Tokens per block: {avg_tokens_per_block:.2f}")
    print(f"  Estimated speedup: {estimated_speedup:.2f}x")
    print(f"\n  Per-position accuracy:")
    for k in range(block_size - 1):
        if pos_counts[k] > 0:
            print(f"    pos {k+1}: {pos_accs[k]}/{pos_counts[k]} ({pos_accs[k]/pos_counts[k]:.1%})")
    print(f"\n  Timing ({total_clips} clips, {total_output_tokens} output tokens):")
    print(f"    Target forward: {total_target_time:.1f}s")
    print(f"    Draft forward:  {total_draft_time:.1f}s")
    print(f"    Draft overhead: {total_draft_time/max(total_target_time,1e-6):.1%}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_path", type=str, required=True,
                        help="Path to AutoVLA SFT checkpoint (.ckpt)")
    parser.add_argument("--target_config", type=str, required=True,
                        help="Path to training config YAML")
    parser.add_argument("--draft_path", type=str, required=True,
                        help="Path to draft checkpoint (.pt)")
    parser.add_argument("--target_outputs_dir", type=str, required=True,
                        help="Dir of pre-generated target outputs")
    parser.add_argument("--num_draft_layers", type=int, default=3)
    parser.add_argument("--block_size", type=int, default=8)
    parser.add_argument("--mask_token_id", type=int, default=151643)
    parser.add_argument("--num_clips", type=int, default=100)
    parser.add_argument("--eval_offset", type=int, default=22000,
                        help="Skip first N files (use val split)")
    parser.add_argument("--warm_start", action="store_true")
    args = parser.parse_args()

    device = "cuda"

    print(f"Loading target from {args.target_path}...")
    with open(args.target_config) as f:
        config = yaml.safe_load(f)

    from models.autovla import SFTAutoVLA
    target_model = SFTAutoVLA(config)
    ckpt = torch.load(args.target_path, map_location="cpu", weights_only=False)
    target_model.load_state_dict(ckpt["state_dict"], strict=False)
    vlm = target_model.autovla.vlm.to(device).eval()
    embed_tokens, lm_head = get_embed_and_head(vlm)

    print(f"Building draft (layers={args.num_draft_layers}, bs={args.block_size})...")
    draft = build_dflash_draft(
        vlm,
        num_draft_layers=args.num_draft_layers,
        block_size=args.block_size,
        mask_token_id=args.mask_token_id,
        warm_start=False,
    )
    draft = draft.to(torch.bfloat16).to(device)
    load_draft_checkpoint(draft, args.draft_path, device)
    draft.eval()

    draft_target_layer_ids = draft.target_layer_ids
    print(f"  target_layer_ids: {draft_target_layer_ids}")

    for p in vlm.parameters():
        p.requires_grad = False
    for p in draft.parameters():
        p.requires_grad = False

    all_files = sorted(glob.glob(os.path.join(args.target_outputs_dir, "*.pt")))
    val_files = all_files[args.eval_offset:args.eval_offset + args.num_clips]
    print(f"Total files: {len(all_files)}, evaluating {len(val_files)} "
          f"(offset={args.eval_offset})")

    evaluate(vlm, draft, embed_tokens, lm_head,
             draft_target_layer_ids, val_files, args.block_size,
             args.mask_token_id, device, args.num_clips, split="val")

if __name__ == "__main__":
    main()
