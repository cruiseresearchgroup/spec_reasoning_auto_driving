from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader, DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speculative_decoding.dflash_qwen25vl import (
    build_dflash_draft,
    extract_context_feature,
    get_embed_and_head,
    load_draft_checkpoint,
)
from speculative_decoding.train_draft import block_diffusion_loss

class SFTDraftDataset(Dataset):

    def __init__(self, sft_dataset, processor, max_samples=None, cot_only=True):
        self.processor = processor
        if cot_only:
            self.indices = []
            for i in range(len(sft_dataset)):
                entry = sft_dataset.scenes[i]
                self.indices.append(i)
                if max_samples and len(self.indices) >= max_samples * 2:
                    break
            self.sft_dataset = sft_dataset
            self._cot_only = True
        else:
            self.indices = list(range(min(max_samples or len(sft_dataset), len(sft_dataset))))
            self.sft_dataset = sft_dataset
            self._cot_only = False
        self.max_samples = max_samples

    def __len__(self):
        return min(self.max_samples or len(self.indices), len(self.indices))

    def __getitem__(self, idx):
        try:
            real_idx = self.indices[idx] if idx < len(self.indices) else idx
            sample = self.sft_dataset[real_idx]
            if sample is None:
                return None

            text = sample.get("text", "")
            if not text:
                return None

            if self._cot_only and "<think>" not in text:
                return None

            marker = "<|im_start|>assistant\n"
            marker_pos = text.find(marker)
            if marker_pos < 0:
                return None
            prompt_text = text[:marker_pos + len(marker)]

            inputs_full = self.processor(
                text=[text],
                videos=sample.get("video_inputs"),
                padding=True,
                return_tensors="pt",
            )
            inputs_prompt = self.processor(
                text=[prompt_text],
                videos=sample.get("video_inputs"),
                padding=True,
                return_tensors="pt",
            )

            prompt_len = inputs_prompt["input_ids"].shape[1]
            full_len = inputs_full["input_ids"].shape[1]
            num_generated = full_len - prompt_len

            if num_generated < 2:
                return None

            result = {
                "input_ids": inputs_full["input_ids"].squeeze(0),
                "prompt_len": prompt_len,
                "num_generated": num_generated,
            }
            for vkey in ["pixel_values_videos", "video_grid_thw"]:
                if vkey in inputs_full and inputs_full[vkey] is not None:
                    val = inputs_full[vkey]
                    if val.is_floating_point():
                        val = val.to(torch.bfloat16)
                    result[vkey] = val
            return result

        except Exception as e:
            return None

def skip_none_collate(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return torch.utils.data.dataloader.default_collate(batch)

_debug_counter = [0]

def train_step(
    target_vlm, draft, embed_tokens, lm_head, batch,
    draft_target_layer_ids, block_size, mask_token_id, device,
    overlapping_blocks=False, random_mask=False,
):
    input_ids = batch["input_ids"].to(device)
    inputs = {"input_ids": input_ids}
    for vkey in ["pixel_values_videos", "video_grid_thw"]:
        if vkey in batch:
            val = batch[vkey].to(device)
            if vkey == "video_grid_thw" and val.dim() == 3:
                val = val.squeeze(0)
            elif vkey == "pixel_values_videos" and val.dim() == 3:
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
        for vkey in ["pixel_values_videos", "video_grid_thw"]:
            if inputs.get(vkey) is not None:
                target_kwargs[vkey] = inputs[vkey]
        target_out = target_vlm(**target_kwargs)

    target_hidden = extract_context_feature(target_out.hidden_states, draft_target_layer_ids)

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

    for start in all_starts:
        end = start + block_size
        block_ids = input_ids[:, start:end].clone()

        if random_mask:
            num_maskable = block_size - 1
            num_masked = torch.randint(1, num_maskable + 1, (1,)).item()
            mask_positions = torch.randperm(num_maskable)[:num_masked] + 1
            block_ids[:, mask_positions] = mask_token_id
        else:
            block_ids[:, 1:] = mask_token_id

        noise_embedding = embed_tokens(block_ids)
        ctx_hidden = target_hidden[:, :start, :]
        ctx_len = ctx_hidden.shape[1]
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

    if not all_draft_logits:
        return None

    draft_logits_cat = torch.cat(all_draft_logits, dim=1)
    labels_cat = torch.cat(all_labels, dim=1)

    losses = block_diffusion_loss(draft_logits_cat, labels_cat, block_size)
    return losses

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_path", type=str, required=True)
    parser.add_argument("--target_config", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_clips", type=int, default=20000)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--save_interval", type=int, default=2000)
    parser.add_argument("--num_draft_layers", type=int, default=3)
    parser.add_argument("--block_size", type=int, default=16)
    parser.add_argument("--mask_token_id", type=int, default=151662)
    parser.add_argument("--warm_start", action="store_true")
    parser.add_argument("--pretrained_draft", type=str, default=None)
    parser.add_argument("--overlapping_blocks", action="store_true")
    parser.add_argument("--random_mask", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_split", type=str, default="train")
    args = parser.parse_args()

    import yaml
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "config.json"), "w") as f:
            json.dump(vars(args), f, indent=2)

    if rank == 0:
        print(f"Loading target from {args.target_path}...")
    with open(args.target_config) as f:
        config = yaml.safe_load(f)
    from models.autovla import SFTAutoVLA
    target_model = SFTAutoVLA(config)
    ckpt = torch.load(args.target_path, map_location="cpu", weights_only=False)
    target_model.load_state_dict(ckpt["state_dict"], strict=False)
    vlm = target_model.autovla.vlm.to(device).eval()
    embed_tokens, lm_head = get_embed_and_head(vlm)
    processor = target_model.autovla.processor

    if rank == 0:
        print(f"Building draft (layers={args.num_draft_layers}, bs={args.block_size})...")
    draft = build_dflash_draft(
        vlm, num_draft_layers=args.num_draft_layers,
        block_size=args.block_size, mask_token_id=args.mask_token_id,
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

    from dataset_utils.sft_dataset import SFTDataset
    data_config = config["data"][args.data_split]
    sft_dataset = SFTDataset(data_config, config["model"], processor)
    train_data = SFTDraftDataset(sft_dataset, processor, max_samples=args.max_clips, cot_only=True)

    if rank == 0:
        print(f"Train: {len(train_data)} scenes (CoT only, from {len(sft_dataset)} total)")

    train_sampler = DistributedSampler(train_data, num_replicas=world_size, rank=rank, shuffle=True)
    train_loader = DataLoader(train_data, batch_size=1, sampler=train_sampler,
                              num_workers=0, collate_fn=skip_none_collate)

    optimizer = torch.optim.AdamW(draft.parameters(), lr=args.lr, weight_decay=0.01)
    num_steps = args.num_epochs * len(train_loader) // args.grad_accum_steps
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(num_steps, 1), eta_min=0)

    global_step = 0
    for epoch in range(args.num_epochs):
        train_sampler.set_epoch(epoch)
        draft.train()
        epoch_wce, epoch_uce, epoch_samples = 0.0, 0.0, 0

        for i, batch in enumerate(train_loader):
            if batch is None:
                continue

            losses = train_step(
                target_vlm=vlm, draft=draft_module,
                embed_tokens=embed_tokens, lm_head=lm_head,
                batch=batch, draft_target_layer_ids=draft_module.target_layer_ids,
                block_size=args.block_size, mask_token_id=args.mask_token_id,
                device=device,
                overlapping_blocks=args.overlapping_blocks,
                random_mask=args.random_mask,
            )

            if losses is None:
                continue

            total_loss = losses["loss"] / args.grad_accum_steps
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

                if rank == 0 and global_step % args.log_interval == 0:
                    avg_wce = epoch_wce / max(epoch_samples, 1)
                    avg_uce = epoch_uce / max(epoch_samples, 1)
                    lr = scheduler.get_last_lr()[0]
                    print(f"  epoch {epoch+1} step {global_step}/{num_steps} | "
                          f"wce={avg_wce:.4f} ce={avg_uce:.4f} | lr={lr:.2e}")

                if rank == 0 and global_step % args.save_interval == 0:
                    ckpt_path = os.path.join(args.output_dir, f"draft_step_{global_step}.pt")
                    torch.save(draft_module.state_dict(), ckpt_path)
                    print(f"  saved: {ckpt_path}")

        if rank == 0:
            avg_wce = epoch_wce / max(epoch_samples, 1)
            avg_uce = epoch_uce / max(epoch_samples, 1)
            print(f"Epoch {epoch+1}/{args.num_epochs} | wce={avg_wce:.4f} ce={avg_uce:.4f}")
            ckpt_path = os.path.join(args.output_dir, f"draft_epoch_{epoch+1}.pt")
            torch.save(draft_module.state_dict(), ckpt_path)
            print(f"  saved: {ckpt_path}")

    if rank == 0:
        final_path = os.path.join(args.output_dir, "draft_final.pt")
        torch.save(draft_module.state_dict(), final_path)
        print(f"Training complete. Final: {final_path}")

    if dist.is_initialized():
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
