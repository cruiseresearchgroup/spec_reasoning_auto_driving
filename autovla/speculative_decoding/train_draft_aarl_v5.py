from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.optim import AdamW

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speculative_decoding.autovla_compat import safe_load_pdms_state_dict

from speculative_decoding.dflash_qwen25vl import (
    build_dflash_draft,
    extract_context_feature,
    get_embed_and_head,
    load_draft_checkpoint,
)

MASK_ID_DEFAULT = 151662
EOS_ID = 151645
ACTION_START_ID_DEFAULT = 151665

def is_main(rank): return rank == 0

def _load_target_vlm(args, device):
    if args.use_direct_vlm_load:
        from transformers import Qwen2_5_VLForConditionalGeneration
        if not args.qwen_base_path:
            raise ValueError("--use_direct_vlm_load requires --qwen_base_path")
        vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.qwen_base_path, torch_dtype=torch.bfloat16,
            device_map=str(device),
        )
        ckpt = torch.load(args.target_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"]
        embed_key = next(k for k in sd if k.endswith("embed_tokens.weight") and "vlm" in k)
        ckpt_vocab = sd[embed_key].shape[0]
        if vlm.get_input_embeddings().weight.shape[0] != ckpt_vocab:
            vlm.resize_token_embeddings(ckpt_vocab)

        def _remap(k: str) -> str:
            if k.startswith("visual."):
                return "model." + k
            if k.startswith("model.layers."):
                return "model.language_model.layers." + k[len("model.layers."):]
            if k == "model.embed_tokens.weight":
                return "model.language_model.embed_tokens.weight"
            if k == "model.norm.weight":
                return "model.language_model.norm.weight"
            return k

        prefix = "autovla.vlm."
        vlm_sd = {_remap(k[len(prefix):]): v for k, v in sd.items()
                  if k.startswith(prefix)}
        missing, unexpected = vlm.load_state_dict(vlm_sd, strict=False)
        print(f"[load] direct VLM load: missing={len(missing)} unexpected={len(unexpected)}",
              flush=True)
        return vlm.eval()
    else:
        import yaml
        with open(args.target_config) as f:
            cfg = yaml.safe_load(f)
        from models.autovla import SFTAutoVLA
        target_model = SFTAutoVLA(cfg)
        safe_load_pdms_state_dict(target_model, args.target_path)
        return target_model.autovla.vlm.to(device).eval()

def _get_embed_and_head(vlm):
    try:
        return get_embed_and_head(vlm)
    except AttributeError:
        return vlm.get_input_embeddings(), vlm.get_output_embeddings()

class TargetOutputDataset(Dataset):
    def __init__(self, output_dir, max_samples=None, offset=0):
        all_files = sorted(glob.glob(os.path.join(output_dir, "*.pt")))
        all_files = all_files[offset:]
        if max_samples is not None:
            all_files = all_files[:max_samples]
        self.files = all_files

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        try:
            d = torch.load(self.files[idx], weights_only=False)
        except Exception:
            return None
        prompt_ids = d["prompt_input_ids"].squeeze(0)
        output_ids = d["output_token_ids"]
        full_ids = torch.cat([prompt_ids, output_ids], dim=0)
        out = {
            "input_ids": full_ids,
            "prompt_len": int(d["prompt_len"]),
            "num_generated": int(d["num_generated"]),
        }
        for vkey in ["pixel_values_videos", "video_grid_thw"]:
            if vkey in d:
                v = d[vkey]
                if v.is_floating_point():
                    v = v.to(torch.bfloat16)
                out[vkey] = v
        return out

def collate_one(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return batch[0]

@torch.no_grad()
def update_ref_model(ref_module, trainable_module, mode="replace", ema_alpha=0.9):
    if mode == "replace":
        ref_module.load_state_dict(trainable_module.state_dict(), strict=False)
    elif mode == "ema":
        ref_state = dict(ref_module.named_parameters())
        for name, p_train in trainable_module.named_parameters():
            if name in ref_state:
                ref_state[name].data.mul_(ema_alpha).add_(
                    p_train.data.to(ref_state[name].dtype), alpha=1.0 - ema_alpha,
                )
    ref_module.eval()

_FORBIDDEN_SAMPLE_IDS = (151652, 151653, 151654, 151655, 151656)

def _multinomial_safe(probs: torch.Tensor, num_samples: int,
                      forbidden_ids=_FORBIDDEN_SAMPLE_IDS) -> torch.Tensor:
    probs = probs.clone()
    probs[..., list(forbidden_ids)] = 0.0
    row_sum = probs.sum(dim=-1, keepdim=True)
    bad = ~torch.isfinite(row_sum) | (row_sum <= 0)
    if bad.any():
        V = probs.shape[-1]
        uniform = torch.zeros_like(probs)
        uniform[..., :] = 1.0 / (V - len(forbidden_ids))
        uniform[..., list(forbidden_ids)] = 0.0
        probs = torch.where(bad.expand_as(probs), uniform, probs)
        row_sum = probs.sum(dim=-1, keepdim=True)
    probs = probs / row_sum
    return torch.multinomial(probs, num_samples, replacement=True)

def build_block_pos_ids(
    *, use_3d_rope: bool, target_3d_pos: Optional[torch.Tensor],
    context_len: int, block_start_global: int, block_size: int,
    device: torch.device,
) -> torch.Tensor:
    if not use_3d_rope:
        return torch.arange(context_len + block_size, device=device).unsqueeze(0)

    assert target_3d_pos is not None, "use_3d_rope requires target_3d_pos"
    ctx_pos_3d = target_3d_pos[:, :, :context_len]
    full_len = target_3d_pos.shape[2]
    real_end = min(block_start_global + block_size, full_len)
    last_pos = target_3d_pos[:, :, block_start_global:real_end]
    pad_len = block_size - last_pos.shape[2]
    if pad_len > 0:
        last_real = target_3d_pos[:, :, full_len - 1:full_len]
        offsets = torch.arange(1, pad_len + 1, device=device, dtype=last_real.dtype).view(1, 1, -1)
        last_pos = torch.cat([last_pos, last_real + offsets], dim=2)
    return torch.cat([ctx_pos_3d, last_pos], dim=2)

def draft_block_logits(
    draft, embed_tokens, lm_head,
    target_hidden_states, target_layer_ids,
    context_len: int, anchor_token_id: int,
    block_size: int, mask_token_id: int,
    device: torch.device,
    *, use_3d_rope: bool,
    target_3d_pos: Optional[torch.Tensor],
    block_start_global: int,
) -> torch.Tensor:
    ctx_all = extract_context_feature(target_hidden_states, target_layer_ids)
    ctx_hidden = ctx_all[:, :context_len, :]

    noise_tokens = torch.full(
        (1, block_size), mask_token_id, dtype=torch.long, device=device,
    )
    noise_tokens[0, 0] = anchor_token_id
    noise_emb = embed_tokens(noise_tokens)

    pos_ids = build_block_pos_ids(
        use_3d_rope=use_3d_rope, target_3d_pos=target_3d_pos,
        context_len=context_len, block_start_global=block_start_global,
        block_size=block_size, device=device,
    )

    draft_hidden = draft(
        target_hidden=ctx_hidden, noise_embedding=noise_emb,
        position_ids=pos_ids,
    )
    return lm_head(draft_hidden[:, -(block_size - 1):, :]).squeeze(0)

def _broadcast_visual_kwargs(visual_kwargs: dict, K: int) -> dict:
    out = {}
    for vkey in ("pixel_values_videos", "video_grid_thw",
                 "pixel_values", "image_grid_thw"):
        if vkey in visual_kwargs:
            v = visual_kwargs[vkey]
            out[vkey] = v.unsqueeze(0).expand(K, *v.shape).reshape(
                K * v.shape[0], *v.shape[1:]
            )
    return out

@torch.no_grad()
def _target_teacher_forced_action_match(
    target_vlm,
    mixed_full_seqs: torch.Tensor,
    visual_kwargs: dict,
    action_positions_in_output: torch.Tensor,
    gt_action_tokens: torch.Tensor,
    prompt_len: int,
    k_chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    K = mixed_full_seqs.shape[0]
    device = mixed_full_seqs.device
    if action_positions_in_output.numel() == 0:
        zeros = torch.zeros((K, 0), device=device)
        return zeros, zeros

    logits_indices = (prompt_len - 1) + action_positions_in_output
    matches_chunks, ces_chunks = [], []
    chunk = max(1, k_chunk_size)
    for s in range(0, K, chunk):
        e = min(s + chunk, K)
        cur = e - s
        seqs = mixed_full_seqs[s:e]

        kwargs = dict(input_ids=seqs, use_cache=False, return_dict=True)
        kwargs.update(_broadcast_visual_kwargs(visual_kwargs, cur))

        out = target_vlm(**kwargs)
        logits_at_actions = out.logits[:, logits_indices, :]
        top1 = logits_at_actions.argmax(dim=-1)
        matches_chunks.append(
            (top1 == gt_action_tokens.unsqueeze(0)).float()
        )
        ce = F.cross_entropy(
            logits_at_actions.reshape(-1, logits_at_actions.shape[-1]),
            gt_action_tokens.unsqueeze(0).expand(cur, -1).reshape(-1),
            reduction="none",
        ).reshape(cur, -1)
        ces_chunks.append(ce)
        del out, logits_at_actions

    matches = torch.cat(matches_chunks, dim=0)
    ces = torch.cat(ces_chunks, dim=0)
    return matches, ces

@torch.no_grad()
def _target_autoregressive_action_match(
    target_vlm,
    contam_prefixes: torch.Tensor,
    visual_kwargs: dict,
    gt_action_tokens: torch.Tensor,
    k_chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    K = contam_prefixes.shape[0]
    n_actions = gt_action_tokens.shape[0]
    device = contam_prefixes.device
    if n_actions == 0:
        zeros = torch.zeros((K, 0), device=device)
        return zeros, zeros

    matches_chunks, ces_chunks = [], []
    chunk = max(1, k_chunk_size)
    for s in range(0, K, chunk):
        e = min(s + chunk, K)
        cur = e - s
        prefix = contam_prefixes[s:e]

        prefill_kw = dict(
            input_ids=prefix, use_cache=True, return_dict=True,
        )
        prefill_kw.update(_broadcast_visual_kwargs(visual_kwargs, cur))
        out = target_vlm(**prefill_kw)
        past = out.past_key_values
        logits_step = out.logits[:, -1, :]

        chunk_matches = []
        chunk_ces = []
        for j in range(n_actions):
            top1 = logits_step.argmax(dim=-1)
            chunk_matches.append((top1 == gt_action_tokens[j]).float())
            ce_j = F.cross_entropy(
                logits_step, gt_action_tokens[j].expand(cur),
                reduction="none",
            )
            chunk_ces.append(ce_j)
            if j == n_actions - 1:
                break
            out = target_vlm(
                input_ids=top1.unsqueeze(-1),
                past_key_values=past,
                use_cache=True,
                return_dict=True,
            )
            past = out.past_key_values
            logits_step = out.logits[:, -1, :]
        matches_chunks.append(torch.stack(chunk_matches, dim=1))
        ces_chunks.append(torch.stack(chunk_ces, dim=1))
        del out, past, logits_step

    matches = torch.cat(matches_chunks, dim=0)
    ces = torch.cat(ces_chunks, dim=0)
    return matches, ces

def _compute_block_loss(
    *, target_vlm, draft, draft_ref, embed_tokens, lm_head,
    target_hidden_states, target_3d_pos,
    input_ids, prompt_len, num_gen, visual_kwargs,
    block_start, contam_pos_local, contam_mode, contam_N_legacy,
    args, device, rng,
    P, N, B_size, K,
    cumulative_prefix: Optional[dict] = None,
) -> Optional[dict]:
    output_start = prompt_len
    anchor_token = int(input_ids[0, output_start + block_start].item())
    context_len = output_start + block_start
    block_start_global = output_start + block_start

    logits = draft_block_logits(
        draft, embed_tokens, lm_head,
        target_hidden_states, draft.target_layer_ids,
        context_len, anchor_token, B_size, args.mask_token_id, device,
        use_3d_rope=args.use_3d_rope, target_3d_pos=target_3d_pos,
        block_start_global=block_start_global,
    )
    with torch.no_grad():
        ref_logits = draft_block_logits(
            draft_ref, embed_tokens, lm_head,
            target_hidden_states, draft_ref.target_layer_ids,
            context_len, anchor_token, B_size, args.mask_token_id, device,
            use_3d_rope=args.use_3d_rope, target_3d_pos=target_3d_pos,
            block_start_global=block_start_global,
        )

    B_minus_1 = B_size - 1
    gt_available = min(B_minus_1, N - block_start - 1)
    if gt_available <= 0:
        return None

    greedy_pred = logits.argmax(dim=-1)
    gt_start = output_start + block_start + 1
    target_greedy_block = input_ids[0, gt_start:gt_start + gt_available]
    greedy_matches_gt = (greedy_pred[:gt_available] == target_greedy_block)
    matched_full = torch.zeros(B_minus_1, dtype=torch.bool, device=device)
    rejected_full = torch.zeros(B_minus_1, dtype=torch.bool, device=device)
    matched_full[:gt_available] = greedy_matches_gt
    rejected_full[:gt_available] = ~greedy_matches_gt
    rejected_pos_idx_full = torch.nonzero(rejected_full[:gt_available], as_tuple=False).flatten()
    R = int(rejected_full.sum().item())

    if contam_pos_local is None:
        if contam_mode == "scattered_N":
            contam_pos_local = rejected_pos_idx_full[:contam_N_legacy].tolist()
        elif contam_mode == "fixed_m":
            m_eff = min(contam_N_legacy, gt_available)
            contam_pos_local = list(range(m_eff))
        else:
            raise ValueError(f"contam_mode {contam_mode} requires contam_pos_local")
    contam_pos_local = [int(p) for p in contam_pos_local if 0 <= int(p) < gt_available]

    contam_full = torch.zeros(B_minus_1, dtype=torch.bool, device=device)
    if contam_pos_local:
        contam_full[torch.tensor(contam_pos_local, dtype=torch.long, device=device)] = True
    stochastic_full = contam_full & rejected_full

    sampled = greedy_pred.unsqueeze(1).expand(-1, K).clone()
    n_stoch = int(stochastic_full.sum().item())
    if n_stoch > 0:
        probs_stoch = F.softmax(logits[stochastic_full] / args.temperature, dim=-1)
        sampled_stoch = _multinomial_safe(probs_stoch, K)
        sampled[stochastic_full] = sampled_stoch

    log_probs_all = F.log_softmax(logits, dim=-1)
    log_probs_sampled = torch.gather(
        log_probs_all.unsqueeze(1).expand(-1, K, -1), -1,
        sampled.unsqueeze(-1),
    ).squeeze(-1)
    seq_log_probs = (log_probs_sampled * stochastic_full.unsqueeze(1).float()).sum(dim=0)

    matches_pre = (sampled[:gt_available] == target_greedy_block.unsqueeze(1))
    accepted_length = matches_pre.long().cumprod(dim=0).sum(dim=0).float()

    if contam_pos_local:
        contam_t = torch.tensor(contam_pos_local, dtype=torch.long, device=device)
        gt_at_contam = input_ids[0, gt_start + contam_t]
        sampled_at_contam = sampled[contam_t, :]
        match_at = (sampled_at_contam == gt_at_contam.unsqueeze(1)).float()
        r_text_sim = match_at.mean(dim=0)
    else:
        r_text_sim = torch.zeros(K, device=device)

    r_traj = torch.zeros(K, device=device)
    r_match_mean = torch.zeros((), device=device)
    r_miss_mean = torch.zeros((), device=device)
    r_ce_mean = torch.zeros((), device=device)
    if args.w_traj != 0.0 and contam_pos_local and (
        args.w_match != 0.0 or args.w_miss != 0.0 or args.w_ce != 0.0
    ):
        gt_output = input_ids[0, prompt_len:prompt_len + N]
        action_mask_in_output = gt_output >= args.action_start_id
        action_positions = action_mask_in_output.nonzero(as_tuple=False).flatten()
        if action_positions.numel() > 0:
            mixed_outputs = []
            for k in range(K):
                mc = gt_output.clone()
                if cumulative_prefix:
                    for buf_pos, samples_K in cumulative_prefix.items():
                        if 0 <= buf_pos < mc.shape[0]:
                            mc[buf_pos] = samples_K[k]
                for p in contam_pos_local:
                    mc[block_start + 1 + p] = sampled[p, k]
                mixed_outputs.append(mc)
            mixed_outputs = torch.stack(mixed_outputs, dim=0)
            gt_action_tokens = gt_output[action_positions]

            if args.reward_mode == "teacher_forced":
                prompt_only = input_ids[0, :prompt_len].unsqueeze(0).expand(K, -1)
                mixed_full_seqs = torch.cat([prompt_only, mixed_outputs], dim=1)
                matches, ces = _target_teacher_forced_action_match(
                    target_vlm, mixed_full_seqs, visual_kwargs,
                    action_positions, gt_action_tokens,
                    prompt_len, args.k_chunk_size,
                )
            elif args.reward_mode == "autoregressive":
                first_action_local = int(action_positions[0].item())
                contam_cot = mixed_outputs[:, :first_action_local]
                prompt_only = input_ids[0, :prompt_len].unsqueeze(0).expand(K, -1)
                contam_prefixes = torch.cat([prompt_only, contam_cot], dim=1)
                matches, ces = _target_autoregressive_action_match(
                    target_vlm, contam_prefixes, visual_kwargs,
                    gt_action_tokens, args.k_chunk_size,
                )
            else:
                raise ValueError(f"Unknown reward_mode: {args.reward_mode}")

            r_match_k = matches.mean(dim=1)
            r_miss_k = -(1.0 - matches).mean(dim=1)
            r_ce_k = -ces.mean(dim=1)
            r_traj = (args.w_match * r_match_k
                      + args.w_miss * r_miss_k
                      + args.w_ce * r_ce_k)
            r_match_mean = r_match_k.mean()
            r_miss_mean = r_miss_k.mean()
            r_ce_mean = r_ce_k.mean()

    rewards = args.w_traj * r_traj + args.w_text * r_text_sim
    baseline = rewards.mean()
    advantage = rewards - baseline
    rl_loss = -(advantage.detach() * seq_log_probs).mean()

    with torch.no_grad():
        log_ref = F.log_softmax(ref_logits, dim=-1)
        ref_greedy = ref_logits.argmax(dim=-1)
    log_pi = F.log_softmax(logits, dim=-1)
    pi = log_pi.exp()
    kl_per_pos = (pi * (log_pi - log_ref)).sum(dim=-1)

    if args.anchor_source == "policy":
        anchor_weight = matched_full.float()
    elif args.anchor_source == "ref":
        ref_matches_full = torch.zeros(B_minus_1, dtype=torch.bool, device=device)
        ref_matches_full[:gt_available] = (
            ref_greedy[:gt_available] == target_greedy_block
        )
        anchor_weight = ref_matches_full.float()
    elif args.anchor_source == "weighted_all":
        ref_matches_full = torch.zeros(B_minus_1, dtype=torch.bool, device=device)
        ref_matches_full[:gt_available] = (
            ref_greedy[:gt_available] == target_greedy_block
        )
        anchor_weight = torch.full_like(kl_per_pos, args.anchor_rejected_weight)
        anchor_weight[ref_matches_full] = 1.0
        in_gt_mask = torch.zeros(B_minus_1, dtype=torch.bool, device=device)
        in_gt_mask[:gt_available] = True
        anchor_weight = anchor_weight * in_gt_mask.float()
    else:
        raise ValueError(f"Unknown anchor_source: {args.anchor_source}")

    weight_sum = anchor_weight.sum()
    if weight_sum > 0:
        kl_loss = (kl_per_pos * anchor_weight).sum() / weight_sum
    else:
        kl_loss = torch.zeros((), device=device)
    n_matched = int((anchor_weight > 0).sum().item())

    if gt_available > 0:
        sft_ce = F.cross_entropy(
            logits[:gt_available], target_greedy_block, reduction="mean",
        )
        greedy_match = (logits[:gt_available].argmax(-1) == target_greedy_block).float().mean()
    else:
        sft_ce = torch.zeros((), device=device)
        greedy_match = torch.zeros((), device=device)

    total_loss = rl_loss + args.kl_weight * kl_loss + args.w_sft * sft_ce
    accept_rate = accepted_length / max(gt_available, 1)

    if contam_pos_local:
        contam_t = torch.tensor(contam_pos_local, dtype=torch.long, device=device)
        block_sampled_at_contam = sampled[contam_t, :].detach()
    else:
        block_sampled_at_contam = torch.zeros((0, K), dtype=torch.long, device=device)

    return {
        "total_loss": total_loss,
        "rl_loss": rl_loss.detach(),
        "kl_loss": kl_loss.detach(),
        "sft_loss": sft_ce.detach(),
        "greedy_match": greedy_match.detach(),
        "mean_reward": rewards.mean().detach(),
        "std_reward": rewards.std().detach(),
        "mean_accepted": accepted_length.mean().detach(),
        "max_accepted": accepted_length.max().detach(),
        "gt_available": torch.tensor(float(gt_available), device=device),
        "mean_accept_rate": accept_rate.mean().detach(),
        "n_rejected": torch.tensor(float(R), device=device),
        "n_matched": torch.tensor(float(n_matched), device=device),
        "r_text_sim_mean": r_text_sim.mean().detach(),
        "r_traj_mean": r_traj.mean().detach(),
        "r_match_mean": r_match_mean.detach(),
        "r_miss_mean": r_miss_mean.detach(),
        "r_ce_mean": r_ce_mean.detach(),
        "n_contaminated": int(len(contam_pos_local)),
        "chosen_block_start": torch.tensor(float(block_start), device=device),
        "block_sampled_at_contam": block_sampled_at_contam,
    }

def _compute_one_group_loss(
    *, target_vlm, draft, draft_ref, embed_tokens, lm_head,
    target_hidden_states, target_3d_pos,
    input_ids, prompt_len, num_gen, visual_kwargs,
    visited: list[dict],
    args, device, rng,
    P: int, N: int, B_size: int, K: int,
) -> Optional[dict]:
    if not visited:
        return None

    per_block_logits = []
    per_block_ref_logits = []
    per_block_contam = []
    per_block_meta = []

    for bk in visited:
        bs = bk["block_start"]
        anchor = bk["anchor_token"]
        ctx_len = bk["context_len"]
        block_start_global = bk["block_start_global"]

        logits = draft_block_logits(
            draft, embed_tokens, lm_head,
            target_hidden_states, draft.target_layer_ids,
            ctx_len, anchor, B_size, args.mask_token_id, device,
            use_3d_rope=args.use_3d_rope, target_3d_pos=target_3d_pos,
            block_start_global=block_start_global,
        )
        with torch.no_grad():
            ref_logits = draft_block_logits(
                draft_ref, embed_tokens, lm_head,
                target_hidden_states, draft_ref.target_layer_ids,
                ctx_len, anchor, B_size, args.mask_token_id, device,
                use_3d_rope=args.use_3d_rope, target_3d_pos=target_3d_pos,
                block_start_global=block_start_global,
            )

        per_block_logits.append(logits)
        per_block_ref_logits.append(ref_logits)
        per_block_contam.append(bk["contam_offsets"])
        per_block_meta.append(bk)

    gt_output = input_ids[0, prompt_len:prompt_len + N]
    mixed_outputs_base = gt_output.unsqueeze(0).expand(K, -1).clone()

    seq_log_probs = torch.zeros(K, device=device)
    all_kl_per_pos = []

    for bi, bk in enumerate(per_block_meta):
        logits = per_block_logits[bi]
        contam_offs = per_block_contam[bi]
        bs = bk["block_start"]
        if not contam_offs:
            continue
        contam_t = torch.tensor(contam_offs, dtype=torch.long, device=device)
        contam_logits = logits[contam_t]
        probs = F.softmax(contam_logits / args.temperature, dim=-1)
        samples = _multinomial_safe(probs, K)

        log_probs_all = F.log_softmax(logits, dim=-1)
        log_probs_at_contam = torch.gather(
            log_probs_all[contam_t].unsqueeze(1).expand(-1, K, -1), -1,
            samples.unsqueeze(-1),
        ).squeeze(-1)
        seq_log_probs = seq_log_probs + log_probs_at_contam.sum(dim=0)

        for j, off in enumerate(contam_offs):
            buf_pos = bs + 1 + off
            mixed_outputs_base[:, buf_pos] = samples[j]

    action_mask = gt_output >= args.action_start_id
    action_positions = action_mask.nonzero(as_tuple=False).flatten()

    rewards = torch.zeros(K, device=device)
    r_match_mean = torch.zeros((), device=device)
    r_miss_mean = torch.zeros((), device=device)
    r_ce_mean = torch.zeros((), device=device)
    r_traj = torch.zeros(K, device=device)
    r_text_sim = torch.zeros(K, device=device)

    if action_positions.numel() > 0 and args.w_traj != 0.0 and (
        args.w_match != 0.0 or args.w_miss != 0.0 or args.w_ce != 0.0
    ):
        gt_action_tokens = gt_output[action_positions]
        if args.reward_mode == "teacher_forced":
            prompt_only = input_ids[0, :prompt_len].unsqueeze(0).expand(K, -1)
            mixed_full_seqs = torch.cat([prompt_only, mixed_outputs_base], dim=1)
            matches, ces = _target_teacher_forced_action_match(
                target_vlm, mixed_full_seqs, visual_kwargs,
                action_positions, gt_action_tokens,
                prompt_len, args.k_chunk_size,
            )
        else:
            first_action_local = int(action_positions[0].item())
            contam_cot = mixed_outputs_base[:, :first_action_local]
            prompt_only = input_ids[0, :prompt_len].unsqueeze(0).expand(K, -1)
            contam_prefixes = torch.cat([prompt_only, contam_cot], dim=1)
            matches, ces = _target_autoregressive_action_match(
                target_vlm, contam_prefixes, visual_kwargs,
                gt_action_tokens, args.k_chunk_size,
            )
        r_match_k = matches.mean(dim=1)
        r_miss_k = -(1.0 - matches).mean(dim=1)
        r_ce_k = -ces.mean(dim=1)
        r_traj = (args.w_match * r_match_k
                  + args.w_miss * r_miss_k
                  + args.w_ce * r_ce_k)
        r_match_mean = r_match_k.mean()
        r_miss_mean = r_miss_k.mean()
        r_ce_mean = r_ce_k.mean()

    all_contam_buf_positions = []
    all_sampled_per_K = []
    for bi, bk in enumerate(per_block_meta):
        bs = bk["block_start"]
        contam_offs = per_block_contam[bi]
        if not contam_offs:
            continue
        for off in contam_offs:
            buf_pos = bs + 1 + off
            all_contam_buf_positions.append(buf_pos)
            all_sampled_per_K.append(mixed_outputs_base[:, buf_pos])
    if all_contam_buf_positions:
        gt_at_contam = gt_output[torch.tensor(all_contam_buf_positions,
                                              dtype=torch.long, device=device)]
        sampled_at = torch.stack(all_sampled_per_K, dim=0)
        r_text_sim = (sampled_at == gt_at_contam.unsqueeze(1)).float().mean(dim=0)

    rewards = args.w_traj * r_traj + args.w_text * r_text_sim
    baseline = rewards.mean()
    advantage = rewards - baseline
    rl_loss = -(advantage.detach() * seq_log_probs).mean()

    total_kl_num = torch.zeros((), device=device)
    total_kl_den = torch.zeros((), device=device)
    for bi, bk in enumerate(per_block_meta):
        logits = per_block_logits[bi]
        ref_logits = per_block_ref_logits[bi]
        gt_avail = bk["gt_avail"]
        B_minus_1 = B_size - 1
        if gt_avail <= 0:
            continue
        with torch.no_grad():
            log_ref = F.log_softmax(ref_logits, dim=-1)
            ref_greedy = ref_logits.argmax(dim=-1)
        log_pi = F.log_softmax(logits, dim=-1)
        pi = log_pi.exp()
        kl_per_pos = (pi * (log_pi - log_ref)).sum(dim=-1)
        gt_b = input_ids[0, P + bk["block_start"] + 1:P + bk["block_start"] + 1 + gt_avail]
        if args.anchor_source == "policy":
            draft_greedy = logits.argmax(dim=-1)
            matched_b = torch.zeros(B_minus_1, dtype=torch.bool, device=device)
            matched_b[:gt_avail] = (draft_greedy[:gt_avail] == gt_b)
            anchor_w = matched_b.float()
        elif args.anchor_source == "ref":
            ref_matched_b = torch.zeros(B_minus_1, dtype=torch.bool, device=device)
            ref_matched_b[:gt_avail] = (ref_greedy[:gt_avail] == gt_b)
            anchor_w = ref_matched_b.float()
        elif args.anchor_source == "weighted_all":
            ref_matched_b = torch.zeros(B_minus_1, dtype=torch.bool, device=device)
            ref_matched_b[:gt_avail] = (ref_greedy[:gt_avail] == gt_b)
            anchor_w = torch.full_like(kl_per_pos, args.anchor_rejected_weight)
            anchor_w[ref_matched_b] = 1.0
            in_gt_mask = torch.zeros(B_minus_1, dtype=torch.bool, device=device)
            in_gt_mask[:gt_avail] = True
            anchor_w = anchor_w * in_gt_mask.float()
        else:
            raise ValueError(f"Unknown anchor_source: {args.anchor_source}")
        total_kl_num = total_kl_num + (kl_per_pos * anchor_w).sum()
        total_kl_den = total_kl_den + anchor_w.sum()
    kl_loss = total_kl_num / total_kl_den if total_kl_den > 0 \
        else torch.zeros((), device=device)

    sft_num = torch.zeros((), device=device)
    sft_den = 0
    greedy_match_num = torch.zeros((), device=device)
    greedy_match_den = 0
    for bi, bk in enumerate(per_block_meta):
        logits = per_block_logits[bi]
        gt_avail = bk["gt_avail"]
        if gt_avail <= 0:
            continue
        bs = bk["block_start"]
        gt_block = input_ids[0, P + bs + 1:P + bs + 1 + gt_avail]
        sft_num = sft_num + F.cross_entropy(
            logits[:gt_avail], gt_block, reduction="mean",
        )
        sft_den += 1
        greedy_match_num = greedy_match_num + (
            logits[:gt_avail].argmax(-1) == gt_block
        ).float().mean()
        greedy_match_den += 1
    sft_loss = sft_num / sft_den if sft_den > 0 else torch.zeros((), device=device)
    greedy_match = greedy_match_num / greedy_match_den if greedy_match_den > 0 \
        else torch.zeros((), device=device)

    total_loss = rl_loss + args.kl_weight * kl_loss + args.w_sft * sft_loss

    n_contam_total = sum(len(c) for c in per_block_contam)
    return {
        "total_loss": total_loss,
        "rl_loss": rl_loss.detach(),
        "kl_loss": kl_loss.detach(),
        "sft_loss": sft_loss.detach(),
        "greedy_match": greedy_match.detach(),
        "mean_reward": rewards.mean().detach(),
        "std_reward": rewards.std().detach(),
        "mean_accepted": torch.tensor(0.0, device=device),
        "max_accepted": torch.tensor(0.0, device=device),
        "gt_available": torch.tensor(float(visited[0]["gt_avail"]), device=device),
        "mean_accept_rate": torch.tensor(0.0, device=device),
        "n_rejected": torch.tensor(float(sum(b["n_rejected_in_block"] for b in per_block_meta)),
                                   device=device),
        "n_matched": total_kl_den.detach(),
        "r_text_sim_mean": r_text_sim.mean().detach(),
        "r_traj_mean": r_traj.mean().detach(),
        "r_match_mean": r_match_mean.detach(),
        "r_miss_mean": r_miss_mean.detach(),
        "r_ce_mean": r_ce_mean.detach(),
        "rej_list_size": torch.tensor(-1.0, device=device),
        "n_candidates": torch.tensor(-1.0, device=device),
        "chosen_block_start": torch.tensor(float(visited[0]["block_start"]), device=device),
        "n_blocks": torch.tensor(float(len(visited)), device=device),
        "n_contaminated_total": torch.tensor(float(n_contam_total), device=device),
    }

@torch.no_grad()
def _walk_blocks(
    *, draft, embed_tokens, lm_head,
    target_hidden_states, target_3d_pos,
    input_ids, prompt_len, num_gen,
    args, device, rng,
) -> list[dict]:
    P = prompt_len
    N = num_gen
    B_size = args.block_size
    cap = (args.multiblock_max_total if args.multiblock_max_total > 0
           else max(1, int(round(args.multiblock_max_rate * N))))

    def _block_rejections(b: int) -> tuple[Optional[int], list[int], int]:
        ctx_len_b = P + b
        anchor_b = int(input_ids[0, P + b].item())
        gt_avail_b = min(B_size - 1, N - b - 1)
        if gt_avail_b <= 0:
            return None, [], gt_avail_b
        logits_b = draft_block_logits(
            draft, embed_tokens, lm_head,
            target_hidden_states, draft.target_layer_ids,
            ctx_len_b, anchor_b, B_size, args.mask_token_id, device,
            use_3d_rope=args.use_3d_rope, target_3d_pos=target_3d_pos,
            block_start_global=P + b,
        )
        gp_b = logits_b.argmax(dim=-1)
        gt_b = input_ids[0, P + b + 1:P + b + 1 + gt_avail_b]
        mismatches_b = (gp_b[:gt_avail_b] != gt_b)
        rej_offsets = torch.nonzero(mismatches_b).flatten().tolist()
        first_rej = rej_offsets[0] if rej_offsets else None
        return first_rej, rej_offsets, gt_avail_b

    visited: list[dict] = []
    cumulative = 0

    if args.multiblock_walker == "filter_first":
        candidates_with_rej = []
        for b in range(N - 1):
            fr, rej_offs, gt_avail_b = _block_rejections(b)
            if fr is not None:
                candidates_with_rej.append((b, fr, rej_offs, gt_avail_b))
        cursor = 0
        for (bs, fr, rej_offs, gt_avail_b) in candidates_with_rej:
            if cumulative >= cap or bs < cursor:
                if cumulative >= cap:
                    break
                continue
            if args.multiblock_contam == "consecutive_N":
                contam = list(range(fr, min(fr + args.multiblock_N, gt_avail_b)))
            else:
                contam = list(rej_offs)
            contam = contam[:max(0, cap - cumulative)]
            if not contam:
                continue
            visited.append({
                "block_start": bs,
                "anchor_token": int(input_ids[0, P + bs].item()),
                "context_len": P + bs,
                "block_start_global": P + bs,
                "contam_offsets": contam,
                "gt_avail": gt_avail_b,
                "first_rej_offset": fr,
                "n_rejected_in_block": len(rej_offs),
            })
            cumulative += len(contam)
            cursor = bs + (max(contam) + 1 if contam else fr + 1)
        return visited

    block_start = 0
    while block_start < N - 1 and cumulative < cap:
        fr, rej_offs, gt_avail_b = _block_rejections(block_start)
        if gt_avail_b <= 0:
            break
        if fr is None:
            block_start += B_size
            continue
        if args.multiblock_contam == "consecutive_N":
            contam = list(range(fr, min(fr + args.multiblock_N, gt_avail_b)))
        else:
            contam = list(rej_offs)
        contam = contam[:max(0, cap - cumulative)]
        if not contam:
            break
        visited.append({
            "block_start": block_start,
            "anchor_token": int(input_ids[0, P + block_start].item()),
            "context_len": P + block_start,
            "block_start_global": P + block_start,
            "contam_offsets": contam,
            "gt_avail": gt_avail_b,
            "first_rej_offset": fr,
            "n_rejected_in_block": len(rej_offs),
        })
        cumulative += len(contam)
        block_start = block_start + fr + 1
    return visited

def rl_step(
    target_vlm, draft, draft_ref, embed_tokens, lm_head,
    batch, args, device, rng,
) -> Optional[dict]:
    input_ids = batch["input_ids"].unsqueeze(0).to(device)
    prompt_len = int(batch["prompt_len"])
    num_gen = int(batch["num_generated"])
    seq_len = input_ids.shape[1]
    P = prompt_len
    N = num_gen
    B_size = args.block_size
    if N < 2:
        return None

    vkw = {}
    for vkey in ["pixel_values_videos", "video_grid_thw"]:
        if vkey in batch:
            val = batch[vkey].to(device)
            if val.dim() == 3 and vkey in ("video_grid_thw", "pixel_values_videos"):
                val = val.squeeze(0)
            vkw[vkey] = val

    with torch.no_grad():
        target_out = target_vlm(
            input_ids=input_ids, use_cache=False,
            output_hidden_states=True, return_dict=True, **vkw,
        )

    target_3d_pos = None
    if args.use_3d_rope:
        with torch.no_grad():
            rope_idx_fn = getattr(getattr(target_vlm, "model", None), "get_rope_index", None) \
                or target_vlm.get_rope_index
            target_3d_pos, _ = rope_idx_fn(
                input_ids,
                image_grid_thw=vkw.get("image_grid_thw"),
                video_grid_thw=vkw.get("video_grid_thw"),
            )

    if args.multiblock_N > 0 or args.multiblock_walker == "spec_decode_seq":
        visited = _walk_blocks(
            draft=draft, embed_tokens=embed_tokens, lm_head=lm_head,
            target_hidden_states=target_out.hidden_states,
            target_3d_pos=target_3d_pos,
            input_ids=input_ids, prompt_len=P, num_gen=N,
            args=args, device=device, rng=rng,
        )
        if not visited:
            return None

        if args.contam_aggregation == "one_group":
            out = _compute_one_group_loss(
                target_vlm=target_vlm,
                draft=draft, draft_ref=draft_ref,
                embed_tokens=embed_tokens, lm_head=lm_head,
                target_hidden_states=target_out.hidden_states,
                target_3d_pos=target_3d_pos,
                input_ids=input_ids, prompt_len=P, num_gen=N, visual_kwargs=vkw,
                visited=visited,
                args=args, device=device, rng=rng,
                P=P, N=N, B_size=B_size, K=args.k_samples,
            )
            return out

        block_outs: list[dict] = []
        prev_contam_buf: dict[int, torch.Tensor] = {}
        K = args.k_samples
        cumulative = 0
        for bk in visited:
            contam_pos = bk["contam_offsets"]
            bs = bk["block_start"]
            if not contam_pos:
                continue
            cumulative_prefix = None
            if args.contam_aggregation == "cumulative" and prev_contam_buf:
                cumulative_prefix = dict(prev_contam_buf)

            bl = _compute_block_loss(
                target_vlm=target_vlm,
                draft=draft, draft_ref=draft_ref,
                embed_tokens=embed_tokens, lm_head=lm_head,
                target_hidden_states=target_out.hidden_states,
                target_3d_pos=target_3d_pos,
                input_ids=input_ids, prompt_len=P, num_gen=N, visual_kwargs=vkw,
                block_start=bs, contam_pos_local=contam_pos,
                contam_mode=None, contam_N_legacy=0,
                args=args, device=device, rng=rng,
                P=P, N=N, B_size=B_size, K=K,
                cumulative_prefix=cumulative_prefix,
            )
            if bl is None:
                continue
            block_outs.append(bl)
            cumulative += len(contam_pos)
            if args.contam_aggregation == "cumulative" and "block_sampled_at_contam" in bl:
                samples_at_contam = bl["block_sampled_at_contam"]
                for j, off in enumerate(contam_pos):
                    buf_pos = bs + 1 + off
                    prev_contam_buf[buf_pos] = samples_at_contam[j]

        if not block_outs:
            return None
        total_loss = sum(b["total_loss"] for b in block_outs) / len(block_outs)
        def _avg(key):
            return sum(b[key] for b in block_outs) / len(block_outs)
        return {
            "total_loss": total_loss,
            "rl_loss": _avg("rl_loss"),
            "kl_loss": _avg("kl_loss"),
            "mean_reward": _avg("mean_reward"),
            "std_reward": _avg("std_reward"),
            "mean_accepted": _avg("mean_accepted"),
            "max_accepted": _avg("max_accepted"),
            "gt_available": _avg("gt_available"),
            "mean_accept_rate": _avg("mean_accept_rate"),
            "n_rejected": _avg("n_rejected"),
            "n_matched": _avg("n_matched"),
            "r_text_sim_mean": _avg("r_text_sim_mean"),
            "r_traj_mean": _avg("r_traj_mean"),
            "r_match_mean": _avg("r_match_mean"),
            "r_miss_mean": _avg("r_miss_mean"),
            "r_ce_mean": _avg("r_ce_mean"),
            "sft_loss": _avg("sft_loss"),
            "greedy_match": _avg("greedy_match"),
            "rej_list_size": torch.tensor(-1.0, device=device),
            "n_candidates": torch.tensor(-1.0, device=device),
            "chosen_block_start": torch.tensor(float(block_outs[0]["chosen_block_start"]), device=device),
            "n_blocks": torch.tensor(float(len(block_outs)), device=device),
            "n_contaminated_total": torch.tensor(float(cumulative), device=device),
        }

    candidates = list(range(0, max(N - 2, 0) + 1))
    decay = args.block_start_decay
    weights = [decay ** b for b in candidates]
    block_start = rng.choices(candidates, weights=weights, k=1)[0]
    rej_list_size = -1
    n_candidates = len(candidates)
    if args.contamination_N > 0:
        contam_mode, contam_N_leg = "scattered_N", args.contamination_N
    else:
        contam_mode, contam_N_leg = "fixed_m", args.subst_m
    out_legacy = _compute_block_loss(
        target_vlm=target_vlm,
        draft=draft, draft_ref=draft_ref,
        embed_tokens=embed_tokens, lm_head=lm_head,
        target_hidden_states=target_out.hidden_states,
        target_3d_pos=target_3d_pos,
        input_ids=input_ids, prompt_len=P, num_gen=N, visual_kwargs=vkw,
        block_start=block_start, contam_pos_local=None,
        contam_mode=contam_mode, contam_N_legacy=contam_N_leg,
        args=args, device=device, rng=rng,
        P=P, N=N, B_size=B_size, K=args.k_samples,
    )
    if out_legacy is None:
        return None
    out_legacy["rej_list_size"] = torch.tensor(float(rej_list_size), device=device)
    out_legacy["n_candidates"] = torch.tensor(float(n_candidates), device=device)
    return out_legacy

import re as _re

def _find_latest_step_ckpt(output_dir: str) -> Optional[str]:
    paths = glob.glob(os.path.join(output_dir, "draft_step_*.pt"))
    def step_of(p):
        m = _re.search(r"draft_step_(\d+)\.pt$", p)
        return int(m.group(1)) if m else -1
    paths = [p for p in paths if step_of(p) >= 0]
    if not paths:
        return None
    paths.sort(key=step_of)
    return paths[-1]

def _train_state_path_for(draft_ckpt_path: str) -> str:
    d, base = os.path.split(draft_ckpt_path)
    if base.startswith("draft_step_"):
        return os.path.join(d, "train_state_step_" + base[len("draft_step_"):])
    if base.startswith("draft_epoch_"):
        return os.path.join(d, "train_state_epoch_" + base[len("draft_epoch_"):])
    return os.path.join(d, "train_state_" + base)

def _prune_old_train_states(output_dir: str, keep_path: str) -> None:
    for p in glob.glob(os.path.join(output_dir, "train_state_step_*.pt")):
        if p != keep_path:
            try:
                os.remove(p)
            except OSError:
                pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_path", required=True)
    ap.add_argument("--target_config", default=None,
                    help="Required when NOT using --use_direct_vlm_load.")
    ap.add_argument("--init_draft_path", required=True)
    ap.add_argument("--target_outputs_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--use_direct_vlm_load", action="store_true",
                    help="Bypass SFTAutoVLA; load Qwen2_5_VL directly and remap state_dict. "
                         "Required when navsim deps are not installed (e.g., gpu-server).")
    ap.add_argument("--qwen_base_path", default=None,
                    help="Path to base Qwen2.5-VL-3B-Instruct. Required with "
                         "--use_direct_vlm_load.")
    ap.add_argument("--num_draft_layers", type=int, default=3)
    ap.add_argument("--block_size", type=int, default=8)
    ap.add_argument("--mask_token_id", type=int, default=MASK_ID_DEFAULT)
    ap.add_argument("--max_clips", type=int, default=22000)
    ap.add_argument("--eval_offset", type=int, default=0)
    ap.add_argument("--num_epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--k_samples", type=int, default=10,
                    help="Number of rollouts per training step (group size for GRPO baseline). "
                         "Default 10.")
    ap.add_argument("--k_chunk_size", type=int, default=5,
                    help="Memory chunk size for the K-rollout target forward in r_traj. "
                         "With K=10, chunk=5 → 2 batched target forwards per step.")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--w_traj", type=float, default=1.0,
                    help="Overall weight on r_traj (target-side action-token reward). Set 0 to disable.")
    ap.add_argument("--reward_mode", choices=["teacher_forced", "autoregressive"],
                    default="teacher_forced",
                    help="How to evaluate r_traj. "
                         "teacher_forced (cheap, 1 batched forward): feed [prompt + contam_CoT + "
                         "GT_actions] through target, read top-1 + CE at GT-action positions. "
                         "autoregressive (~10x compute): greedy-decode n_actions tokens from "
                         "[prompt + contam_CoT], compare to GT action sequence.")
    ap.add_argument("--w_match", type=float, default=1.0,
                    help="Per-position +1 reward when target's top-1 matches GT action.")
    ap.add_argument("--w_miss", type=float, default=0.0,
                    help="Per-position -1 penalty when target's top-1 misses GT action. "
                         "Combined with w_match=1, w_miss=1 gives a centered reward in [-1, 1].")
    ap.add_argument("--w_ce", type=float, default=0.0,
                    help="Per-position -CE reward on (target.logits, gt_action). "
                         "Continuous signal; combine or use alone.")
    ap.add_argument("--w_text", type=float, default=0.5,
                    help="Weight on r_text_sim (token-match fraction at contam positions).")
    ap.add_argument("--w_sft", type=float, default=0.5,
                    help="Weight on SUPERVISED cross-entropy loss against GT block tokens at "
                         "every predicted position in every visited block. This is the only "
                         "term that pins per-token greedy accuracy; without it the policy "
                         "gradient drifts the draft's argmax away from target's. Set 0 to "
                         "disable.")
    ap.add_argument("--action_start_id", type=int, default=ACTION_START_ID_DEFAULT,
                    help="First token id treated as an action codeword. AutoVLA v5/v6 = 151665.")
    ap.add_argument("--subst_m", type=int, default=6,
                    help="Legacy v2 fixed-m substitution. Used only when contamination_N==0 "
                         "AND multiblock_N==0.")
    ap.add_argument("--contamination_N", type=int, default=4,
                    help="Substitute draft's first N greedy-rejected positions into GT. "
                         "Scattered-mismatch semantics (legacy single-block).")
    ap.add_argument("--multiblock_N", type=int, default=0,
                    help="v5: CONSECUTIVE positions to contaminate per rejection block, starting "
                         "at first greedy rejection. 0 = disabled (single-block).")
    ap.add_argument("--multiblock_max_total", type=int, default=-1,
                    help="v5: cumulative contam-position budget per training step. "
                         "Set to a positive integer for an absolute cap. "
                         "Set to -1 (default) to use --multiblock_max_rate instead.")
    ap.add_argument("--multiblock_max_rate", type=float, default=0.25,
                    help="Fractional cap on cumulative contam positions: cap = rate * N "
                         "where N=num_generated. Used only when multiblock_max_total<0. "
                         "Default 0.25 → 25%% of the output sequence per step.")
    ap.add_argument("--multiblock_walker", choices=["filter_first", "spec_decode_seq"],
                    default="spec_decode_seq",
                    help="filter_first: precompute the rejection-block list (old behavior). "
                         "spec_decode_seq: sequential walk from block_start=0, advancing by "
                         "first_rej + 1 each block (spec-decode-style; recommended).")
    ap.add_argument("--multiblock_contam", choices=["consecutive_N", "all_rejected"],
                    default="all_rejected",
                    help="consecutive_N: contaminate multiblock_N consecutive offsets starting "
                         "at the first rejection (old behavior, includes 'passenger' correct "
                         "positions). all_rejected: contaminate every rejected offset in the "
                         "block (skip correct positions).")
    ap.add_argument("--contam_aggregation", choices=["isolated", "cumulative", "one_group"],
                    default="one_group",
                    help="How K rollouts and loss are aggregated across blocks visited in one "
                         "step. isolated: per-block, each block sees only its own contam (old "
                         "behavior). cumulative: per-block GRPO but block i's K rollouts inherit "
                         "samples from blocks 1..i-1. one_group: single K-rollout group spanning "
                         "ALL walker positions; one baseline, one policy gradient.")
    ap.add_argument("--block_start_decay", type=float, default=0.8,
                    help="Geometric decay for P(b)∝decay^b. Ignored with --filter_to_rejection_blocks.")
    ap.add_argument("--filter_to_rejection_blocks", action="store_true",
                    help="v4: per-batch online rejection filter.")
    ap.add_argument("--kl_weight", type=float, default=0.02)
    ap.add_argument("--anchor_source", choices=["policy", "ref", "weighted_all"], default="ref")
    ap.add_argument("--anchor_rejected_weight", type=float, default=0.05)
    ap.add_argument("--ref_update_interval", type=int, default=0,
                    help="Update reference draft every N steps. 0 = static ref.")
    ap.add_argument("--ref_update_mode", choices=["replace", "ema"], default="replace")
    ap.add_argument("--ref_ema_alpha", type=float, default=0.9)
    ap.add_argument("--ref_update_gate", choices=["none", "train_rolling_rate"], default="none",
                    help="'train_rolling_rate' = only if rolling acc_rate improved over best so far.")
    ap.add_argument("--use_3d_rope", action="store_true",
                    help="Use real 3D M-RoPE positions for the draft (matches SFT --use_3d_rope).")
    ap.add_argument("--log_interval", type=int, default=10)
    ap.add_argument("--save_interval", type=int, default=500)
    ap.add_argument("--topk_save", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--extra_save_steps", type=str, default="",
                    help="Comma-separated step numbers to also save at "
                         "(in addition to save_interval multiples). e.g. '300,350'.")
    ap.add_argument("--resume", type=str, default="",
                    help="Resume training. 'auto' → newest draft_step_*.pt in "
                         "--output_dir; or explicit path to a draft_step_N.pt "
                         "(sibling train_state_step_N.pt restores optimizer / "
                         "epoch / step). Empty string = fresh start.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--wandb_project", default="autovla-dflash-aarl")
    ap.add_argument("--wandb_run_name", default=None)
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    torch.manual_seed(args.seed + rank)
    rng = random.Random(args.seed + rank)

    os.makedirs(args.output_dir, exist_ok=True)
    if is_main(rank):
        with open(os.path.join(args.output_dir, "config.json"), "w") as f:
            json.dump(vars(args), f, indent=2)

    use_wandb = (not args.no_wandb) and is_main(rank)
    if use_wandb:
        import wandb
        wandb.init(project=args.wandb_project, name=args.wandb_run_name,
                   config=vars(args), dir=args.output_dir)

    if is_main(rank):
        print(f"Loading target from {args.target_path} "
              f"(direct={args.use_direct_vlm_load})...", flush=True)
    target_vlm = _load_target_vlm(args, device)
    embed_tokens, lm_head = _get_embed_and_head(target_vlm)
    for p in target_vlm.parameters():
        p.requires_grad = False
    for p in embed_tokens.parameters():
        p.requires_grad = False
    for p in lm_head.parameters():
        p.requires_grad = False

    if is_main(rank):
        print(f"Loading draft init from {args.init_draft_path}...", flush=True)
    draft = build_dflash_draft(
        target_vlm, num_draft_layers=args.num_draft_layers,
        block_size=args.block_size, mask_token_id=args.mask_token_id,
        warm_start=False,
    ).to(torch.bfloat16).to(device).train()
    load_draft_checkpoint(draft, args.init_draft_path, device)
    for p in draft.parameters():
        p.requires_grad = True

    draft_ref = copy.deepcopy(draft).eval()
    for p in draft_ref.parameters():
        p.requires_grad = False

    resume_path: Optional[str] = None
    if args.resume:
        if args.resume == "auto":
            resume_path = _find_latest_step_ckpt(args.output_dir)
            if is_main(rank):
                if resume_path is None:
                    print(f"[resume] auto → no draft_step_*.pt in {args.output_dir}; "
                          f"starting fresh", flush=True)
                else:
                    print(f"[resume] auto → {resume_path}", flush=True)
        else:
            if not os.path.exists(args.resume):
                raise FileNotFoundError(f"--resume path not found: {args.resume}")
            resume_path = args.resume
            if is_main(rank):
                print(f"[resume] explicit → {resume_path}", flush=True)
    if resume_path is not None:
        if is_main(rank) and args.ref_update_interval > 0:
            print(f"[resume] WARNING: ref_update_interval={args.ref_update_interval} "
                  f"— draft_ref is being reset to SFT init (ref history not saved).",
                  flush=True)
        load_draft_checkpoint(draft, resume_path, device)

    n_params = sum(p.numel() for p in draft.parameters() if p.requires_grad)
    if is_main(rank):
        print(f"  Draft trainable: {n_params/1e6:.1f}M | "
              f"block_size={args.block_size} mask_id={args.mask_token_id} "
              f"use_3d_rope={args.use_3d_rope}", flush=True)

    if world > 1:
        dist.barrier()
        draft = DDP(draft, device_ids=[local_rank], find_unused_parameters=True)
    draft_module = draft.module if hasattr(draft, "module") else draft

    train_ds = TargetOutputDataset(
        args.target_outputs_dir, max_samples=args.max_clips, offset=args.eval_offset,
    )
    if is_main(rank):
        print(f"Train clips: {len(train_ds)}", flush=True)
    train_sampler = DistributedSampler(
        train_ds, rank=rank, num_replicas=world, shuffle=True, seed=args.seed,
    ) if world > 1 else None
    train_loader = DataLoader(
        train_ds, batch_size=1, shuffle=(train_sampler is None),
        sampler=train_sampler, num_workers=2, collate_fn=collate_one,
        pin_memory=True, drop_last=False,
    )

    optim = AdamW(
        [p for p in draft.parameters() if p.requires_grad],
        lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0,
    )

    global_step = 0
    start_epoch = 0
    start_epoch_step = 0
    t0 = time.time()
    best_ckpts = []
    roll_window_len = max(1, args.save_interval // max(args.log_interval, 1))
    rolling_acc_rate = deque(maxlen=roll_window_len)
    extra_save_steps = set()
    if args.extra_save_steps.strip():
        for s in args.extra_save_steps.split(","):
            s = s.strip()
            if s:
                extra_save_steps.add(int(s))
    skipped_no_rejection = 0
    seen_clips = 0
    rej_list_sizes: list[float] = []

    if resume_path is not None:
        ts_path = _train_state_path_for(resume_path)
        if os.path.exists(ts_path):
            resume_state = torch.load(ts_path, map_location="cpu", weights_only=False)
            if "optim_state_dict" in resume_state:
                optim.load_state_dict(resume_state["optim_state_dict"])
                for st in optim.state.values():
                    for k, v in st.items():
                        if torch.is_tensor(v):
                            st[k] = v.to(device)
            global_step = int(resume_state.get("global_step", 0))
            start_epoch = int(resume_state.get("epoch", 0))
            start_epoch_step = int(resume_state.get("epoch_step", 0))
            if "rolling_acc_rate" in resume_state:
                rolling_acc_rate.extend(resume_state["rolling_acc_rate"])
            skipped_no_rejection = int(resume_state.get("skipped_no_rejection", 0))
            seen_clips = int(resume_state.get("seen_clips", 0))
            if is_main(rank):
                print(f"[resume] state restored: epoch={start_epoch} "
                      f"epoch_step={start_epoch_step} global_step={global_step} "
                      f"rolling_len={len(rolling_acc_rate)}", flush=True)
        elif is_main(rank):
            print(f"[resume] WARN: no train_state file at {ts_path}; "
                  f"resumed weights only, optimizer / step counters reset.",
                  flush=True)

    for epoch in range(start_epoch, args.num_epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        draft.train()
        skip_batches = start_epoch_step if epoch == start_epoch else 0
        if skip_batches and is_main(rank):
            print(f"[resume] epoch {epoch}: fast-forwarding {skip_batches} batches",
                  flush=True)
        for i, batch in enumerate(train_loader):
            if epoch == start_epoch and i < skip_batches:
                continue
            if args.max_steps and global_step >= args.max_steps:
                break
            if batch is None:
                continue
            try:
                out = rl_step(
                    target_vlm, draft_module, draft_ref, embed_tokens, lm_head,
                    batch, args, device, rng,
                )
            except Exception as e:
                if is_main(rank):
                    import traceback
                    print(f"  step err: {type(e).__name__}: {e}", flush=True)
                    traceback.print_exc()
                torch.cuda.empty_cache()
                continue
            seen_clips += 1
            is_skip = (out is None)

            if is_skip:
                skipped_no_rejection += 1
                zero_loss = sum(
                    p.sum() for p in draft.parameters() if p.requires_grad
                ) * 0.0
                zero_loss.backward()
            else:
                if "rej_list_size" in out:
                    rls = out["rej_list_size"].item()
                    if rls >= 0:
                        rej_list_sizes.append(rls)
                out["total_loss"].backward()

            torch.nn.utils.clip_grad_norm_(
                [p for p in draft.parameters() if p.requires_grad],
                args.max_grad_norm,
            )
            optim.step()
            optim.zero_grad()
            global_step += 1

            if is_skip:
                continue

            if (args.ref_update_interval > 0
                    and global_step % args.ref_update_interval == 0
                    and global_step > 0):
                should_update = True
                if args.ref_update_gate == "train_rolling_rate":
                    if len(rolling_acc_rate) > 0:
                        cur_rate = sum(rolling_acc_rate) / len(rolling_acc_rate)
                        if not hasattr(rl_step, "_best_rate_for_ref"):
                            rl_step._best_rate_for_ref = -1.0
                        if cur_rate > rl_step._best_rate_for_ref:
                            rl_step._best_rate_for_ref = cur_rate
                        else:
                            should_update = False
                if should_update:
                    trainable_module = draft.module if hasattr(draft, "module") else draft
                    update_ref_model(
                        draft_ref, trainable_module,
                        mode=args.ref_update_mode, ema_alpha=args.ref_ema_alpha,
                    )
                    if is_main(rank):
                        print(f"  [ref_update] step={global_step} mode={args.ref_update_mode}: "
                              f"ref updated.", flush=True)

            if is_main(rank) and global_step % args.log_interval == 0:
                rate = global_step / max(time.time() - t0, 1)
                if args.filter_to_rejection_blocks and seen_clips > 0:
                    skip_frac = skipped_no_rejection / max(seen_clips, 1)
                    mean_rls = (sum(rej_list_sizes) / max(len(rej_list_sizes), 1)
                                if rej_list_sizes else 0.0)
                    filter_str = (f"skip%={100*skip_frac:.1f} "
                                  f"rej_n={mean_rls:.1f}/{out['n_candidates'].item():.0f} "
                                  f"bs={out['chosen_block_start'].item():.0f} ")
                else:
                    filter_str = ""
                mb_str = ""
                if args.multiblock_N > 0 and "n_blocks" in out:
                    mb_str = (f"nb={out['n_blocks'].item():.0f} "
                              f"contam={out['n_contaminated_total'].item():.0f} ")
                gm = out.get("greedy_match", None)
                gm_str = f"GREEDY={gm.item():.3f} " if gm is not None else ""
                sft_str = (f"sft={out['sft_loss'].item():.3f} "
                           if "sft_loss" in out else "")
                print(
                    f"  epoch {epoch+1} step {global_step} | "
                    f"rl={out['rl_loss'].item():+.4f} "
                    f"kl={out['kl_loss'].item():.4f} "
                    f"{sft_str}"
                    f"{gm_str}"
                    f"r_traj={out['r_traj_mean'].item():+.3f} "
                    f"(match={out['r_match_mean'].item():.2f} "
                    f"miss={out['r_miss_mean'].item():+.2f} "
                    f"ce={out['r_ce_mean'].item():+.2f}) "
                    f"r_text={out['r_text_sim_mean'].item():.3f} "
                    f"gt_avail={out['gt_available'].item():.0f} "
                    f"{filter_str}{mb_str}| {rate:.2f} steps/s",
                    flush=True,
                )
                skipped_no_rejection = 0
                seen_clips = 0
                rej_list_sizes = []
                rolling_acc_rate.append(out["mean_accept_rate"].item())
                if use_wandb:
                    import wandb
                    wd = {
                        "rl/rl_loss": out["rl_loss"].item(),
                        "rl/kl": out["kl_loss"].item(),
                        "rl/sft_loss": out.get("sft_loss",
                                                torch.tensor(0.0)).item() if "sft_loss" in out else 0.0,
                        "rl/greedy_match": out.get("greedy_match",
                                                    torch.tensor(0.0)).item() if "greedy_match" in out else 0.0,
                        "rl/r_traj": out["r_traj_mean"].item(),
                        "rl/r_match": out["r_match_mean"].item(),
                        "rl/r_miss": out["r_miss_mean"].item(),
                        "rl/r_ce": out["r_ce_mean"].item(),
                        "rl/r_text_sim": out["r_text_sim_mean"].item(),
                        "rl/reward_mean": out["mean_reward"].item(),
                        "rl/mean_accepted": out["mean_accepted"].item(),
                        "rl/gt_available": out["gt_available"].item(),
                        "rl/mean_accept_rate": out["mean_accept_rate"].item(),
                    }
                    if args.filter_to_rejection_blocks:
                        wd["rl/skip_frac"] = skip_frac
                        wd["rl/rej_list_size_mean"] = mean_rls
                        wd["rl/n_candidates"] = out["n_candidates"].item()
                        wd["rl/chosen_block_start"] = out["chosen_block_start"].item()
                    if args.multiblock_N > 0 and "n_blocks" in out:
                        wd["rl/n_blocks"] = out["n_blocks"].item()
                        wd["rl/n_contaminated_total"] = out["n_contaminated_total"].item()
                    wandb.log(wd, step=global_step)

            if (global_step % args.save_interval == 0 or global_step in extra_save_steps) and is_main(rank):
                avg_rate = sum(rolling_acc_rate) / max(len(rolling_acc_rate), 1)
                p_save = os.path.join(args.output_dir, f"draft_step_{global_step}.pt")
                torch.save({
                    "state_dict": draft_module.state_dict(),
                    "mask_token_id": args.mask_token_id,
                    "num_draft_layers": args.num_draft_layers,
                    "block_size": args.block_size,
                    "use_3d_rope": args.use_3d_rope,
                    "rolling_acc_rate": float(avg_rate),
                }, p_save)
                p_ts = _train_state_path_for(p_save)
                torch.save({
                    "global_step": global_step,
                    "epoch": epoch,
                    "epoch_step": i + 1,
                    "optim_state_dict": optim.state_dict(),
                    "rolling_acc_rate": list(rolling_acc_rate),
                    "skipped_no_rejection": skipped_no_rejection,
                    "seen_clips": seen_clips,
                }, p_ts)
                _prune_old_train_states(args.output_dir, keep_path=p_ts)
                if args.topk_save > 0:
                    best_ckpts.append((avg_rate, global_step, p_save))
                    best_ckpts.sort(key=lambda x: -x[0])
                    while len(best_ckpts) > args.topk_save:
                        _, _, evict_path = best_ckpts.pop()
                        if os.path.exists(evict_path):
                            os.remove(evict_path)
                    kept = [(s, f"{a:.3f}") for a, s, _ in best_ckpts]
                    print(f"    -> saved {p_save} rate={avg_rate:.4f} | top-{args.topk_save}: {kept}",
                          flush=True)
                else:
                    print(f"    -> saved {p_save} rate={avg_rate:.4f}", flush=True)

        if args.max_steps and global_step >= args.max_steps:
            break
        if is_main(rank):
            p_ep = os.path.join(args.output_dir, f"draft_epoch_{epoch+1}.pt")
            torch.save({
                "state_dict": draft_module.state_dict(),
                "mask_token_id": args.mask_token_id,
                "num_draft_layers": args.num_draft_layers,
                "block_size": args.block_size,
                "use_3d_rope": args.use_3d_rope,
            }, p_ep)
            p_ep_ts = _train_state_path_for(p_ep)
            torch.save({
                "global_step": global_step,
                "epoch": epoch + 1,
                "epoch_step": 0,
                "optim_state_dict": optim.state_dict(),
                "rolling_acc_rate": list(rolling_acc_rate),
                "skipped_no_rejection": skipped_no_rejection,
                "seen_clips": seen_clips,
            }, p_ep_ts)
            print(f"Epoch {epoch+1} saved: {p_ep}", flush=True)

    if is_main(rank):
        final = os.path.join(args.output_dir, "draft_final.pt")
        torch.save({
            "state_dict": draft_module.state_dict(),
            "mask_token_id": args.mask_token_id,
            "num_draft_layers": args.num_draft_layers,
            "block_size": args.block_size,
            "use_3d_rope": args.use_3d_rope,
        }, final)
        print(f"Training complete. Final: {final}", flush=True)
        if use_wandb:
            import wandb; wandb.finish()

    if dist.is_initialized():
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
