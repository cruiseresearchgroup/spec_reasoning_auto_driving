from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader, DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speculative_decoding.autovla_compat import safe_load_pdms_state_dict

from speculative_decoding.dflash_qwen25vl import (
    DFlashDraftQwen25VL,
    build_dflash_draft,
    extract_context_feature,
    get_embed_and_head,
    load_draft_checkpoint,
)

class TargetOutputDataset(Dataset):
    def __init__(self, output_dir: str, max_samples: int | None = None, offset: int = 0):
        all_files = sorted(glob.glob(os.path.join(output_dir, "*.pt")))
        all_files = all_files[offset:]
        if max_samples is not None:
            all_files = all_files[:max_samples]
        self.files = all_files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        try:
            d = torch.load(self.files[idx], weights_only=False)
        except Exception as e:
            print(f"[WARN] Skipping corrupt file {self.files[idx]}: {e}")
            return None

        prompt_ids = d["prompt_input_ids"].squeeze(0)
        output_ids = d["output_token_ids"]
        full_ids = torch.cat([prompt_ids, output_ids], dim=0)

        result = {
            "input_ids": full_ids,
            "prompt_len": d["prompt_len"],
            "num_generated": d["num_generated"],
        }
        if d.get("output_logits") is not None:
            result["output_logits"] = d["output_logits"]
        for vkey in ["pixel_values_videos", "video_grid_thw", "pixel_values", "image_grid_thw"]:
            if vkey in d:
                val = d[vkey]
                if val.is_floating_point():
                    val = val.to(torch.bfloat16)
                result[vkey] = val
        return result

def block_diffusion_loss(draft_logits, labels, block_size, ignore_index=-100):
    B, L, V = draft_logits.shape

    block_weights = torch.tensor(
        [math.exp(-k / block_size) for k in range(block_size)],
        device=draft_logits.device, dtype=draft_logits.dtype,
    )
    num_repeats = (L + block_size - 1) // block_size
    position_weights = block_weights.repeat(num_repeats)[:L]

    per_token_ce = F.cross_entropy(
        draft_logits.view(-1, V), labels.view(-1),
        ignore_index=ignore_index, reduction="none",
    ).view(B, L)

    valid_mask = (labels != ignore_index).float()
    weighted_ce = per_token_ce * position_weights.unsqueeze(0) * valid_mask
    loss = weighted_ce.sum() / valid_mask.sum().clamp(min=1)
    unweighted_ce = (per_token_ce * valid_mask).sum() / valid_mask.sum().clamp(min=1)

    return {"loss": loss, "weighted_ce": loss, "unweighted_ce": unweighted_ce}

_debug_counter = [0]

def train_step(
    target_vlm, draft, embed_tokens, lm_head, batch,
    draft_target_layer_ids, block_size, mask_token_id, device,
    overlapping_blocks=False, random_mask=False, use_3d_rope=False,
):

    input_ids = batch["input_ids"].to(device)
    inputs = {"input_ids": input_ids}
    for vkey in ["pixel_values_videos", "video_grid_thw", "pixel_values", "image_grid_thw"]:
        if vkey in batch:
            val = batch[vkey].to(device)
            if vkey in ("video_grid_thw", "image_grid_thw") and val.dim() == 3:
                val = val.squeeze(0)
            elif vkey in ("pixel_values_videos", "pixel_values") and val.dim() == 3:
                val = val.squeeze(0)
            inputs[vkey] = val

    seq_len = input_ids.shape[1]
    if seq_len < block_size + 1:
        return None

    with torch.no_grad():
        target_kwargs = dict(
            input_ids=input_ids,
            attention_mask=inputs.get("attention_mask"),
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        for vkey in ["pixel_values_videos", "video_grid_thw", "pixel_values", "image_grid_thw"]:
            if inputs.get(vkey) is not None:
                target_kwargs[vkey] = inputs[vkey]

        target_out = target_vlm(**target_kwargs)

    target_hidden = extract_context_feature(target_out.hidden_states, draft_target_layer_ids)

    target_3d_pos = None
    if use_3d_rope:
        with torch.no_grad():
            rope_owner = target_vlm.model if hasattr(target_vlm.model, "get_rope_index") else target_vlm
            target_3d_pos, _ = rope_owner.get_rope_index(
                input_ids,
                image_grid_thw=inputs.get("image_grid_thw"),
                video_grid_thw=inputs.get("video_grid_thw"),
            )

    if _debug_counter[0] < 3:
        print(f"[DEBUG] input_ids: {input_ids.shape}, hidden: {target_hidden.shape}, "
              f"prompt_len: {batch.get('prompt_len')}", flush=True)
        _debug_counter[0] += 1

    prompt_len = batch.get("prompt_len", 0)
    if isinstance(prompt_len, torch.Tensor):
        prompt_len = prompt_len.item()
    output_start = prompt_len

    if overlapping_blocks:
        all_starts = list(range(output_start, seq_len - block_size))
        if not all_starts:
            return None
        max_blocks = 16
        if len(all_starts) > max_blocks:
            import random as _rng
            all_starts = sorted(_rng.sample(all_starts, max_blocks))
    else:
        all_starts = list(range(output_start, seq_len - block_size, block_size))
        if not all_starts:
            return None

    all_draft_logits = []
    all_labels = []
    all_block_starts = []

    for start in all_starts:
        end = start + block_size
        block_ids = input_ids[:, start:end].clone()

        if random_mask:
            num_maskable = block_size - 1
            num_masked = torch.randint(1, num_maskable + 1, (1,)).item()
            mask_positions = torch.randperm(num_maskable)[:num_masked] + 1
            block_ids[:, mask_positions] = mask_token_id
        else:
            mask_positions = torch.arange(1, block_size)
            block_ids[:, 1:] = mask_token_id

        noise_embedding = embed_tokens(block_ids)
        ctx_hidden = target_hidden[:, :start, :]
        ctx_len = ctx_hidden.shape[1]

        if use_3d_rope and target_3d_pos is not None:
            ctx_pos_3d = target_3d_pos[:, :, :start]
            last_pos = target_3d_pos[:, :, start:start + block_size]
            pos_ids = torch.cat([ctx_pos_3d, last_pos], dim=2)
        else:
            pos_ids = torch.arange(ctx_len + block_size, device=device).unsqueeze(0)

        draft_hidden = draft(
            target_hidden=ctx_hidden,
            noise_embedding=noise_embedding,
            position_ids=pos_ids,
        )
        block_logits = lm_head(draft_hidden[:, -(block_size - 1):, :])
        block_labels = input_ids[:, start + 1:end].clone()

        if random_mask:
            mask_set = set(mask_positions.tolist())
            for k in range(block_size - 1):
                if (k + 1) not in mask_set:
                    block_labels[:, k] = -100

        all_draft_logits.append(block_logits)
        all_labels.append(block_labels)
        all_block_starts.append(start)

    if not all_draft_logits:
        return None

    draft_logits_cat = torch.cat(all_draft_logits, dim=1)
    labels_cat = torch.cat(all_labels, dim=1)

    losses = block_diffusion_loss(draft_logits_cat, labels_cat, block_size)

    kl_weight = batch.get("_kl_weight", 0.0)
    target_logits = batch.get("output_logits")
    if kl_weight > 0 and target_logits is not None and prompt_len > 0:
        target_logits = target_logits.to(device).float()
        kl_loss = torch.tensor(0.0, device=device)
        kl_count = 0
        for bi, start in enumerate(all_block_starts):
            for k in range(block_size - 1):
                global_pos = start + k + 1
                tgt_idx = global_pos - prompt_len
                if 0 <= tgt_idx < target_logits.shape[0]:
                    draft_lp = F.log_softmax(all_draft_logits[bi][0, k, :].float(), dim=-1)
                    target_p = F.softmax(target_logits[tgt_idx, :], dim=-1)
                    kl_loss += F.kl_div(draft_lp, target_p, reduction="sum")
                    kl_count += 1
        if kl_count > 0:
            losses["kl"] = kl_loss / kl_count

    return losses

def setup_distributed():
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size
    return 0, 0, 1

def is_main_process(rank):
    return rank == 0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_path", type=str, required=True,
                        help="Path to AutoVLA SFT checkpoint (.ckpt)")
    parser.add_argument("--target_config", type=str, required=True,
                        help="Path to training config YAML")
    parser.add_argument("--target_outputs_dir", type=str, default=None,
                        help="Dir of pre-generated target outputs (.pt)")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_clips", type=int, default=8000)
    parser.add_argument("--val_clips", type=int, default=1000)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=500)

    parser.add_argument("--num_draft_layers", type=int, default=3)
    parser.add_argument("--block_size", type=int, default=8)
    parser.add_argument("--mask_token_id", type=int, default=151662,
                        help="Mask token (151662=fim_pad). NOT 151643 which is endoftext")
    parser.add_argument("--warm_start", action="store_true",
                        help="Initialize draft from target model layers")
    parser.add_argument("--pretrained_draft", type=str, default=None,
                        help="Path to pretrained draft weights to load")
    parser.add_argument("--overlapping_blocks", action="store_true")
    parser.add_argument("--random_mask", action="store_true")
    parser.add_argument("--kl_weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable verbose logging (sample details, shapes, predictions)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to resume.pt to resume training")
    parser.add_argument("--use_3d_rope", action="store_true",
                        help="Use target's 3D M-RoPE positions in draft (baseline). "
                             "Default: 1D arange (ours, routes attention past pixels)")
    args = parser.parse_args()

    rank, local_rank, world_size = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")

    if is_main_process(rank):
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "config.json"), "w") as f:
            json.dump(vars(args), f, indent=2)

    if is_main_process(rank):
        print(f"Loading target from {args.target_path}...")

    import yaml
    from models.autovla import SFTAutoVLA
    with open(args.target_config) as f:
        config = yaml.safe_load(f)

    target_model = SFTAutoVLA(config)
    safe_load_pdms_state_dict(target_model, args.target_path)
    vlm = target_model.autovla.vlm.to(device).eval()
    embed_tokens, lm_head = get_embed_and_head(vlm)

    if is_main_process(rank):
        print(f"Building draft (layers={args.num_draft_layers}, bs={args.block_size}, warm_start={args.warm_start})...")

    draft = build_dflash_draft(
        vlm,
        num_draft_layers=args.num_draft_layers,
        block_size=args.block_size,
        mask_token_id=args.mask_token_id,
        warm_start=args.warm_start,
    )
    draft = draft.to(torch.bfloat16).to(device)

    if args.pretrained_draft:
        load_draft_checkpoint(draft, args.pretrained_draft, device)

    for p in vlm.parameters():
        p.requires_grad = False
    for p in draft.parameters():
        p.requires_grad = True

    if world_size > 1:
        draft = nn.parallel.DistributedDataParallel(draft, device_ids=[local_rank])
    draft_module = draft.module if hasattr(draft, "module") else draft

    if args.target_outputs_dir and os.path.isdir(args.target_outputs_dir):
        train_data = TargetOutputDataset(args.target_outputs_dir, max_samples=args.max_clips)
        val_data = TargetOutputDataset(args.target_outputs_dir, max_samples=args.val_clips,
                                        offset=args.max_clips)
    else:
        raise ValueError(f"target_outputs_dir required: {args.target_outputs_dir}")

    if is_main_process(rank):
        print(f"Train: {len(train_data)}, Val: {len(val_data)}")
        if args.verbose:
            sample = train_data[0]
            print(f"[VERBOSE] First sample:")
            print(f"  input_ids shape: {sample['input_ids'].shape}")
            print(f"  prompt_len: {sample['prompt_len']}")
            print(f"  num_generated: {sample['num_generated']}")
            for vk in ["pixel_values_videos", "video_grid_thw", "pixel_values", "image_grid_thw"]:
                if vk in sample:
                    print(f"  {vk}: {sample[vk].shape}")
            print(f"  output_logits: {sample['output_logits'].shape if sample.get('output_logits') is not None else 'None'}")
            print(f"[VERBOSE] Draft model:")
            print(f"  target_layer_ids: {draft_module.target_layer_ids}")
            print(f"  block_size: {draft_module.block_size}")
            print(f"  mask_token_id: {draft_module.mask_token_id}")
            print(f"  params: {draft_module.num_parameters/1e6:.1f}M")
            print(f"  trainable: {draft_module.num_trainable_parameters/1e6:.1f}M")

    def skip_none_collate(batch):
        batch = [b for b in batch if b is not None]
        if not batch:
            return None
        return torch.utils.data.dataloader.default_collate(batch)

    train_sampler = DistributedSampler(train_data, num_replicas=world_size, rank=rank, shuffle=True)
    train_loader = DataLoader(train_data, batch_size=1, sampler=train_sampler, num_workers=0,
                              collate_fn=skip_none_collate)

    optimizer = torch.optim.AdamW(draft.parameters(), lr=args.lr, weight_decay=0.01)
    num_steps = args.num_epochs * len(train_loader) // args.grad_accum_steps
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(num_steps, 1), eta_min=0)

    start_epoch = 0
    global_step = 0
    if args.resume:
        if is_main_process(rank):
            print(f"Resuming from {args.resume}...")
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        draft_module.load_state_dict(resume_ckpt["draft"])
        optimizer.load_state_dict(resume_ckpt["optimizer"])
        scheduler.load_state_dict(resume_ckpt["scheduler"])
        global_step = resume_ckpt["global_step"]
        start_epoch = resume_ckpt["epoch"]
        if is_main_process(rank):
            print(f"  Resumed: epoch={start_epoch}, global_step={global_step}")

    for epoch in range(start_epoch, args.num_epochs):
        train_sampler.set_epoch(epoch)
        draft.train()
        epoch_wce, epoch_uce, epoch_samples = 0.0, 0.0, 0

        for i, batch in enumerate(train_loader):
            if batch is None:
                continue
            if args.kl_weight > 0:
                batch["_kl_weight"] = args.kl_weight

            losses = train_step(
                target_vlm=vlm, draft=draft_module,
                embed_tokens=embed_tokens, lm_head=lm_head,
                batch=batch, draft_target_layer_ids=draft_module.target_layer_ids,
                block_size=args.block_size, mask_token_id=args.mask_token_id,
                device=device,
                overlapping_blocks=args.overlapping_blocks,
                random_mask=args.random_mask,
                use_3d_rope=args.use_3d_rope,
            )

            if losses is None:
                if is_main_process(rank) and args.verbose and i < 3:
                    print(f"[VERBOSE] Batch {i}: losses=None (seq too short or no valid blocks)")
                continue

            if is_main_process(rank) and args.verbose and (i == 0 or (global_step > 0 and global_step % 100 == 0)):
                print(f"[VERBOSE] Step {global_step}, batch {i}:")
                print(f"  input_ids: {batch['input_ids'].shape}, prompt_len: {batch.get('prompt_len')}")
                print(f"  loss: {losses['loss'].item():.4f}, wce: {losses['weighted_ce'].item():.4f}, ce: {losses['unweighted_ce'].item():.4f}")
                if "kl" in losses:
                    print(f"  kl: {losses['kl'].item():.4f}")

            total_loss = losses["loss"]
            if "kl" in losses and args.kl_weight > 0:
                total_loss = total_loss + args.kl_weight * losses["kl"]

            total_loss = total_loss / args.grad_accum_steps
            total_loss.backward()

            epoch_wce += losses["weighted_ce"].item()
            epoch_uce += losses["unweighted_ce"].item()
            epoch_samples += 1

            if (i + 1) % args.grad_accum_steps == 0:
                nn.utils.clip_grad_norm_(draft.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if is_main_process(rank) and global_step % args.log_interval == 0:
                    avg_wce = epoch_wce / max(epoch_samples, 1)
                    avg_uce = epoch_uce / max(epoch_samples, 1)
                    lr = scheduler.get_last_lr()[0]
                    print(f"  epoch {epoch+1} step {global_step}/{num_steps} | "
                          f"wce={avg_wce:.4f} ce={avg_uce:.4f} | lr={lr:.2e}")

                if is_main_process(rank) and global_step % args.save_interval == 0:
                    ckpt_path = os.path.join(args.output_dir, f"draft_step_{global_step}.pt")
                    torch.save(draft_module.state_dict(), ckpt_path)
                    resume_path = os.path.join(args.output_dir, "resume.pt")
                    torch.save({
                        "draft": draft_module.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "global_step": global_step,
                        "epoch": epoch,
                    }, resume_path)
                    print(f"  saved: {ckpt_path} + resume.pt")

        if is_main_process(rank):
            avg_wce = epoch_wce / max(epoch_samples, 1)
            avg_uce = epoch_uce / max(epoch_samples, 1)
            print(f"Epoch {epoch+1}/{args.num_epochs} | wce={avg_wce:.4f} ce={avg_uce:.4f}")

            ckpt_path = os.path.join(args.output_dir, f"draft_epoch_{epoch+1}.pt")
            torch.save(draft_module.state_dict(), ckpt_path)
            resume_path = os.path.join(args.output_dir, "resume.pt")
            torch.save({
                "draft": draft_module.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "global_step": global_step,
                "epoch": epoch + 1,
            }, resume_path)
            print(f"  saved: {ckpt_path} + resume.pt")

    if is_main_process(rank):
        final_path = os.path.join(args.output_dir, "draft_final.pt")
        torch.save(draft_module.state_dict(), final_path)
        print(f"Training complete. Final: {final_path}")

    if dist.is_initialized():
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
