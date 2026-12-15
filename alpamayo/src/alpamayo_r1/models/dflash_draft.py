
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn.functional as F
from torch import nn
from alpamayo_r1.models.hf_ckpt import resolve_checkpoint
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from transformers import DynamicCache

from dflash.model import (
    DFlashDraftModel,
    build_target_layer_ids,
    extract_context_feature,
    sample,
)

_QWEN3_FIELDS = (
    "hidden_size",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "hidden_act",
    "max_position_embeddings",
    "rms_norm_eps",
    "rope_theta",
    "rope_scaling",
    "attention_bias",
    "attention_dropout",
    "vocab_size",
    "tie_word_embeddings",
    "initializer_range",
    "use_sliding_window",
    "sliding_window",
    "max_window_layers",
)

def _extract_qwen3_text_config(target: nn.Module):
    cfg = getattr(target, "config", None)
    if cfg is None:
        raise ValueError("target has no .config")
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is None:
        return cfg
    return text_cfg

def build_qwen3_draft_config(
    target: nn.Module,
    num_draft_layers: int = 1,
    block_size: int = 4,
    mask_token_id: Optional[int] = None,
    target_layer_ids: Optional[list[int]] = None,
) -> Qwen3Config:
    text_cfg = _extract_qwen3_text_config(target)

    kwargs = {}
    for f in _QWEN3_FIELDS:
        if hasattr(text_cfg, f):
            kwargs[f] = getattr(text_cfg, f)

    kwargs["num_hidden_layers"] = num_draft_layers

    draft_cfg = Qwen3Config(**kwargs)

    draft_cfg.layer_types = ["full_attention"] * num_draft_layers
    if not hasattr(draft_cfg, "sliding_window") or draft_cfg.sliding_window is None:
        draft_cfg.sliding_window = None

    num_target_layers = getattr(text_cfg, "num_hidden_layers")
    draft_cfg.num_target_layers = num_target_layers
    draft_cfg.block_size = block_size
    if target_layer_ids is None:
        target_layer_ids = build_target_layer_ids(num_target_layers, num_draft_layers)
    draft_cfg.dflash_config = {
        "target_layer_ids": target_layer_ids,
        "mask_token_id": mask_token_id,
    }
    return draft_cfg

def build_dflash_draft_for_qwen3vl(
    target: nn.Module,
    num_draft_layers: int = 1,
    block_size: int = 4,
    mask_token_id: Optional[int] = None,
    target_layer_ids: Optional[list[int]] = None,
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
) -> DFlashDraftModel:
    cfg = build_qwen3_draft_config(
        target,
        num_draft_layers=num_draft_layers,
        block_size=block_size,
        mask_token_id=mask_token_id,
        target_layer_ids=target_layer_ids,
    )
    cfg._attn_implementation = attn_implementation
    cfg.dtype = dtype
    draft = DFlashDraftModel(cfg)
    return draft.to(dtype=dtype)

def load_draft_checkpoint(path: str, map_location="cpu") -> dict:
    path = resolve_checkpoint(path)
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(path, device=str(map_location) if map_location != "cpu" else "cpu")
        return {"state_dict": sd, "mask_token_id": None,
                "num_draft_layers": None, "block_size": None}
    raw = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        return {
            "state_dict": raw["state_dict"],
            "mask_token_id": raw.get("mask_token_id"),
            "num_draft_layers": raw.get("num_draft_layers"),
            "block_size": raw.get("block_size"),
        }
    return {"state_dict": raw, "mask_token_id": None,
            "num_draft_layers": None, "block_size": None}

def _load_state_dict_from_path(path: Union[str, os.PathLike]) -> dict:
    p = Path(path)
    if p.is_dir():
        idx = p / "model.safetensors.index.json"
        if idx.exists():
            from safetensors.torch import load_file

            with open(idx) as f:
                index = json.load(f)
            shards = sorted(set(index["weight_map"].values()))
            state = {}
            for shard in shards:
                state.update(load_file(p / shard))
            return state
        single_st = p / "model.safetensors"
        if single_st.exists():
            from safetensors.torch import load_file

            return load_file(single_st)
        bin_path = p / "pytorch_model.bin"
        if bin_path.exists():
            return torch.load(bin_path, map_location="cpu", weights_only=True)
        raise FileNotFoundError(f"No model weights found under {p}")
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(p)
    return torch.load(p, map_location="cpu", weights_only=True)

def load_dflash_weights(
    draft: DFlashDraftModel,
    weights: Union[str, os.PathLike, dict],
    strict: bool = False,
) -> tuple[list[str], list[str]]:
    state = weights if isinstance(weights, dict) else _load_state_dict_from_path(weights)

    cleaned: dict = {}
    for k, v in state.items():
        nk = k
        for prefix in ("draft_model.", "draft.", "model.draft.", "model."):
            if nk.startswith(prefix):
                nk = nk[len(prefix):]
                break
        cleaned[nk] = v

    missing, unexpected = draft.load_state_dict(cleaned, strict=strict)
    return list(missing), list(unexpected)

def get_target_3d_position_ids(
    target_vlm: nn.Module,
    input_ids: torch.Tensor,
    image_grid_thw: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    vlm = getattr(target_vlm, "vlm", target_vlm)
    B, T = input_ids.shape
    device = input_ids.device

    if image_grid_thw is None or not hasattr(vlm.model, "get_rope_index"):
        p = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        return p.unsqueeze(0).expand(3, -1, -1).contiguous()

    if B == 1:
        pos_3d, _ = vlm.model.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=None,
            attention_mask=attention_mask,
        )
        return pos_3d

    text_cfg = vlm.config.get_text_config()
    vis_start = getattr(text_cfg, "vision_start_token_id", None)
    if vis_start is None:
        vis_start = 151652
    images_per_sample = (input_ids == vis_start).sum(dim=1).tolist()

    pieces = []
    cum = 0
    for b in range(B):
        n_b = int(images_per_sample[b])
        if n_b == 0:
            igt_b = None
        elif image_grid_thw.dim() == 3:
            igt_b = image_grid_thw[b][:n_b]
        else:
            igt_b = image_grid_thw[cum:cum + n_b]
            cum += n_b
        pos_b, _ = vlm.model.get_rope_index(
            input_ids=input_ids[b:b + 1],
            image_grid_thw=igt_b,
            video_grid_thw=None,
            attention_mask=attention_mask[b:b + 1] if attention_mask is not None else None,
        )
        pieces.append(pos_b)
    return torch.cat(pieces, dim=1)

def get_qwen3vl_embed_and_head(target: nn.Module) -> tuple[nn.Embedding, nn.Linear]:
    lm_head = getattr(target, "lm_head", None)
    if lm_head is None:
        raise AttributeError("target has no lm_head")

    candidates = [
        ("model", "language_model", "embed_tokens"),
        ("model", "embed_tokens"),
        ("language_model", "model", "embed_tokens"),
    ]
    for path in candidates:
        obj = target
        ok = True
        for attr in path:
            if not hasattr(obj, attr):
                ok = False
                break
            obj = getattr(obj, attr)
        if ok and isinstance(obj, nn.Embedding):
            return obj, lm_head
    raise AttributeError("Could not locate embed_tokens on Qwen3-VL target")

def _cosine_reveal_schedule(num_maskable: int, num_steps: int) -> list[int]:
    if num_steps <= 1 or num_maskable <= 1:
        return [num_maskable]
    masked_after = [num_maskable] + [
        int(round(num_maskable * math.cos(math.pi / 2 * t / num_steps)))
        for t in range(1, num_steps)
    ] + [0]
    reveals = [masked_after[t - 1] - masked_after[t] for t in range(1, num_steps + 1)]
    reveals = [max(0, r) for r in reveals]
    diff = num_maskable - sum(reveals)
    if diff != 0:
        reveals[-1] += diff
    return [r for r in reveals if r > 0]

def _linear_reveal_schedule(num_maskable: int, num_steps: int) -> list[int]:
    if num_steps <= 1 or num_maskable <= 1:
        return [num_maskable]
    masked_after = [
        int(round(num_maskable * (num_steps - t) / num_steps))
        for t in range(0, num_steps + 1)
    ]
    masked_after[0] = num_maskable
    masked_after[-1] = 0
    reveals = [masked_after[t - 1] - masked_after[t] for t in range(1, num_steps + 1)]
    reveals = [max(0, r) for r in reveals]
    diff = num_maskable - sum(reveals)
    if diff != 0:
        reveals[-1] += diff
    return [r for r in reveals if r > 0]

def _reveal_schedule(num_maskable: int, num_steps: int, schedule: str) -> list[int]:
    if schedule == "cosine":
        return _cosine_reveal_schedule(num_maskable, num_steps)
    if schedule == "linear":
        return _linear_reveal_schedule(num_maskable, num_steps)
    raise ValueError(f"Unknown refinement schedule: {schedule!r}")

@torch.inference_mode()
def vlm_spec_generate(
    target: nn.Module,
    draft: DFlashDraftModel,
    input_ids: torch.LongTensor,
    *,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.Tensor] = None,
    image_grid_thw: Optional[torch.Tensor] = None,
    video_grid_thw: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    max_new_tokens: int = 512,
    stop_token_ids: Optional[list[int]] = None,
    temperature: float = 0.0,
    block_size: Optional[int] = None,
    prune_keep: Optional[torch.LongTensor] = None,
) -> dict:
    target.eval()
    draft.eval()
    device = input_ids.device
    if block_size is None:
        block_size = draft.block_size
    mask_token_id = draft.mask_token_id
    if mask_token_id is None:
        raise ValueError("draft.mask_token_id is not set; pass mask_token_id when building the draft")

    embed_tokens, lm_head = get_qwen3vl_embed_and_head(target)

    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens

    output_ids = torch.full(
        (1, max_length + block_size), mask_token_id, dtype=torch.long, device=device,
    )
    output_ids[:, :num_input_tokens] = input_ids

    past_key_values_target = DynamicCache()
    past_key_values_draft = DynamicCache()

    prefill_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values_target,
        use_cache=True,
        output_hidden_states=True,
        logits_to_keep=1,
        return_dict=True,
    )
    if pixel_values is not None:
        prefill_kwargs["pixel_values"] = pixel_values
    if image_grid_thw is not None:
        prefill_kwargs["image_grid_thw"] = image_grid_thw
    if pixel_values_videos is not None:
        prefill_kwargs["pixel_values_videos"] = pixel_values_videos
    if video_grid_thw is not None:
        prefill_kwargs["video_grid_thw"] = video_grid_thw

    output = target(**prefill_kwargs)

    first_token = sample(output.logits, temperature)
    output_ids[:, num_input_tokens : num_input_tokens + 1] = first_token

    target_hidden = extract_context_feature(output.hidden_states, draft.target_layer_ids)

    draft_position_ids = torch.arange(
        max_length + block_size, device=device, dtype=torch.long
    ).unsqueeze(0)

    _poff = 0
    _first_pos = None
    if prune_keep is not None:
        _poff = num_input_tokens - int(prune_keep.numel())
        target_hidden = target_hidden[:, prune_keep, :]
        _first_pos = torch.cat(
            [draft_position_ids[..., prune_keep],
             draft_position_ids[..., num_input_tokens : num_input_tokens + block_size]], dim=-1)

    acceptance_lengths: list[int] = []
    start = num_input_tokens
    while start < max_length:
        block_output_ids = output_ids[:, start : start + block_size].clone()
        noise_embedding = embed_tokens(block_output_ids)

        draft_hidden = draft(
            target_hidden=target_hidden,
            noise_embedding=noise_embedding,
            position_ids=(_first_pos if (_first_pos is not None and past_key_values_draft.get_seq_length() == 0)
                          else draft_position_ids[
                ..., past_key_values_draft.get_seq_length() + _poff : start + block_size
            ]),
            past_key_values=past_key_values_draft,
            use_cache=True,
        )
        draft_logits = lm_head(draft_hidden[:, -block_size + 1 :, :])
        past_key_values_draft.crop(start - _poff)

        block_output_ids[:, 1:] = sample(draft_logits, temperature=0.0)

        cache_position = torch.arange(
            start, start + block_size, device=device, dtype=torch.long
        )
        verify_out = target(
            input_ids=block_output_ids,
            past_key_values=past_key_values_target,
            cache_position=cache_position,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )

        posterior = sample(verify_out.logits, temperature)
        acceptance_length = (
            (block_output_ids[:, 1:] == posterior[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item()
        )
        output_ids[:, start : start + acceptance_length + 1] = block_output_ids[
            :, : acceptance_length + 1
        ]
        output_ids[:, start + acceptance_length + 1] = posterior[:, acceptance_length]
        start += acceptance_length + 1

        past_key_values_target.crop(start)

        target_hidden = extract_context_feature(
            verify_out.hidden_states, draft.target_layer_ids
        )[:, : acceptance_length + 1, :]

        acceptance_lengths.append(acceptance_length + 1)

        if stop_token_ids is not None and any(
            sid in output_ids[0, num_input_tokens:start + 1].tolist() for sid in stop_token_ids
        ):
            break

    output_ids = output_ids[:, :max_length]
    output_ids = output_ids[:, output_ids[0] != mask_token_id]
    if stop_token_ids is not None:
        stop_t = torch.tensor(stop_token_ids, device=output_ids.device)
        idxs = torch.isin(output_ids[0, num_input_tokens:], stop_t).nonzero(as_tuple=True)[0]
        if idxs.numel() > 0:
            output_ids = output_ids[:, : num_input_tokens + idxs[0].item() + 1]

    return {
        "output_ids": output_ids,
        "num_input_tokens": num_input_tokens,
        "num_output_tokens": output_ids.shape[1] - num_input_tokens,
        "acceptance_lengths": acceptance_lengths,
    }

def build_dflash_draft_from_hf_dir(target: nn.Module, hf_dir: str, device, dtype=torch.bfloat16):
    import json as _json
    from safetensors.torch import load_file

    hf_dir = str(hf_dir)
    with open(os.path.join(hf_dir, "config.json")) as f:
        raw = _json.load(f)
    cfg = Qwen3Config.from_pretrained(hf_dir)
    cfg.layer_types = ["full_attention"] * cfg.num_hidden_layers
    cfg.sliding_window = None
    cfg._attn_implementation = "sdpa"
    text_cfg = _extract_qwen3_text_config(target)
    cfg.num_target_layers = raw.get("num_target_layers", getattr(text_cfg, "num_hidden_layers"))
    cfg.block_size = int(raw["block_size"])
    cfg.dflash_config = {
        "target_layer_ids": list(raw["target_layer_ids"]),
        "mask_token_id": int(raw["mask_token_id"]),
    }
    draft = DFlashDraftModel(cfg)
    sd = load_file(os.path.join(hf_dir, "model.safetensors"))
    missing, unexpected = draft.load_state_dict(sd, strict=False)
    draft = draft.to(dtype).to(device).eval()
    mask_emb = torch.load(os.path.join(hf_dir, "mask_embedding.pt"), map_location="cpu", weights_only=True)
    mask_emb = mask_emb.reshape(-1).to(dtype).to(device)
    meta = {
        "context_len": int(raw.get("context_len", 8)),
        "mask_token_id": int(raw["mask_token_id"]),
        "mask_embedding": mask_emb,
        "target_layer_ids": list(raw["target_layer_ids"]),
        "block_size": int(raw["block_size"]),
        "missing": list(missing), "unexpected": list(unexpected),
    }
    return draft, meta

@torch.inference_mode()
def vlm_spec_generate_ctxwin(
    target: nn.Module,
    draft: DFlashDraftModel,
    input_ids: torch.LongTensor,
    *,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.Tensor] = None,
    image_grid_thw: Optional[torch.Tensor] = None,
    video_grid_thw: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    max_new_tokens: int = 512,
    stop_token_ids: Optional[list[int]] = None,
    temperature: float = 0.0,
    block_size: Optional[int] = None,
    context_len: int = 8,
    mask_embedding: Optional[torch.Tensor] = None,
) -> dict:
    target.eval()
    draft.eval()
    device = input_ids.device
    if block_size is None:
        block_size = draft.block_size
    mask_token_id = draft.mask_token_id
    if mask_token_id is None:
        raise ValueError("draft.mask_token_id is not set")

    embed_tokens, lm_head = get_qwen3vl_embed_and_head(target)
    vocab_size = embed_tokens.weight.shape[0]
    if mask_token_id >= vocab_size and mask_embedding is None:
        raise ValueError(f"mask_token_id={mask_token_id} >= vocab {vocab_size} needs mask_embedding")

    def embed(ids: torch.Tensor) -> torch.Tensor:
        if mask_embedding is None:
            return embed_tokens(ids)
        e = embed_tokens(ids.clamp(max=vocab_size - 1))
        m = (ids == mask_token_id).unsqueeze(-1)
        return torch.where(m, mask_embedding.to(e.dtype).view(1, 1, -1).expand_as(e), e)

    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens
    output_ids = torch.full(
        (1, max_length + block_size), mask_token_id, dtype=torch.long, device=device,
    )
    output_ids[:, :num_input_tokens] = input_ids

    past_key_values_target = DynamicCache()

    prefill_kwargs = dict(
        input_ids=input_ids, attention_mask=attention_mask,
        past_key_values=past_key_values_target, use_cache=True,
        output_hidden_states=True, logits_to_keep=1, return_dict=True,
    )
    if pixel_values is not None:
        prefill_kwargs["pixel_values"] = pixel_values
    if image_grid_thw is not None:
        prefill_kwargs["image_grid_thw"] = image_grid_thw
    if pixel_values_videos is not None:
        prefill_kwargs["pixel_values_videos"] = pixel_values_videos
    if video_grid_thw is not None:
        prefill_kwargs["video_grid_thw"] = video_grid_thw
    output = target(**prefill_kwargs)

    first_token = sample(output.logits, temperature)
    output_ids[:, num_input_tokens : num_input_tokens + 1] = first_token

    target_hidden = extract_context_feature(output.hidden_states, draft.target_layer_ids)[
        :, -context_len:, :
    ].clone()
    draft_position_ids = torch.arange(
        context_len + block_size, device=device, dtype=torch.long
    ).unsqueeze(0)

    acceptance_lengths: list[int] = []
    start = num_input_tokens
    while start < max_length:
        block_output_ids = output_ids[:, start : start + block_size].clone()
        noise_embedding = embed(block_output_ids)
        draft_hidden = draft(
            target_hidden=target_hidden,
            noise_embedding=noise_embedding,
            position_ids=draft_position_ids[:, : target_hidden.shape[1] + block_size],
            past_key_values=None,
            use_cache=False,
        )
        draft_logits = lm_head(draft_hidden[:, 1:, :])
        block_output_ids[:, 1:] = sample(draft_logits, temperature=0.0)

        cache_position = torch.arange(start, start + block_size, device=device, dtype=torch.long)
        verify_out = target(
            input_ids=block_output_ids,
            past_key_values=past_key_values_target,
            cache_position=cache_position,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
        posterior = sample(verify_out.logits, temperature)
        acceptance_length = (
            (block_output_ids[:, 1:] == posterior[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item()
        )
        output_ids[:, start : start + acceptance_length + 1] = block_output_ids[:, : acceptance_length + 1]
        output_ids[:, start + acceptance_length + 1] = posterior[:, acceptance_length]
        start += acceptance_length + 1
        past_key_values_target.crop(start)

        new_ctx = extract_context_feature(verify_out.hidden_states, draft.target_layer_ids)[
            :, : acceptance_length + 1, :
        ]
        target_hidden = torch.cat([target_hidden, new_ctx], dim=1)[:, -context_len:, :]

        acceptance_lengths.append(acceptance_length + 1)
        if stop_token_ids is not None and any(
            sid in output_ids[0, num_input_tokens:start + 1].tolist() for sid in stop_token_ids
        ):
            break

    output_ids = output_ids[:, :max_length]
    output_ids = output_ids[:, output_ids[0] != mask_token_id]
    if stop_token_ids is not None:
        stop_t = torch.tensor(stop_token_ids, device=output_ids.device)
        idxs = torch.isin(output_ids[0, num_input_tokens:], stop_t).nonzero(as_tuple=True)[0]
        if idxs.numel() > 0:
            output_ids = output_ids[:, : num_input_tokens + idxs[0].item() + 1]

    return {
        "output_ids": output_ids,
        "num_input_tokens": num_input_tokens,
        "num_output_tokens": output_ids.shape[1] - num_input_tokens,
        "acceptance_lengths": acceptance_lengths,
    }

@torch.inference_mode()
def vlm_spec_generate_first_ar(
    target: nn.Module,
    draft: DFlashDraftModel,
    input_ids: torch.LongTensor,
    *,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.Tensor] = None,
    image_grid_thw: Optional[torch.Tensor] = None,
    video_grid_thw: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    max_new_tokens: int = 512,
    stop_token_ids: Optional[list[int]] = None,
    temperature: float = 0.0,
    block_size: Optional[int] = None,
) -> dict:
    target.eval()
    draft.eval()
    device = input_ids.device
    if block_size is None:
        block_size = draft.block_size
    mask_token_id = draft.mask_token_id
    if mask_token_id is None:
        raise ValueError("draft.mask_token_id is not set; pass mask_token_id when building the draft")

    embed_tokens, lm_head = get_qwen3vl_embed_and_head(target)

    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens

    output_ids = torch.full(
        (1, max_length + block_size), mask_token_id, dtype=torch.long, device=device,
    )
    output_ids[:, :num_input_tokens] = input_ids

    past_key_values_target = DynamicCache()
    past_key_values_draft = DynamicCache()

    prefill_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values_target,
        use_cache=True,
        output_hidden_states=True,
        logits_to_keep=1,
        return_dict=True,
    )
    if pixel_values is not None:
        prefill_kwargs["pixel_values"] = pixel_values
    if image_grid_thw is not None:
        prefill_kwargs["image_grid_thw"] = image_grid_thw
    if pixel_values_videos is not None:
        prefill_kwargs["pixel_values_videos"] = pixel_values_videos
    if video_grid_thw is not None:
        prefill_kwargs["video_grid_thw"] = video_grid_thw

    output = target(**prefill_kwargs)

    first_token = sample(output.logits, temperature)
    output_ids[:, num_input_tokens : num_input_tokens + 1] = first_token

    target_hidden = extract_context_feature(output.hidden_states, draft.target_layer_ids)

    draft_position_ids = torch.arange(
        max_length + block_size, device=device, dtype=torch.long
    ).unsqueeze(0)

    acceptance_lengths: list[int] = []
    start = num_input_tokens
    while start < max_length:
        ar_cache_pos = torch.arange(start, start + 1, device=device, dtype=torch.long)
        ar_out = target(
            input_ids=output_ids[:, start : start + 1],
            past_key_values=past_key_values_target,
            cache_position=ar_cache_pos,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
        t1 = sample(ar_out.logits, temperature)
        if start + 1 >= max_length:
            output_ids[:, start + 1 : start + 2] = t1
            start += 1
            acceptance_lengths.append(1)
            break
        output_ids[:, start + 1 : start + 2] = t1
        ar_hidden = extract_context_feature(ar_out.hidden_states, draft.target_layer_ids)
        target_hidden = torch.cat([target_hidden, ar_hidden], dim=1)
        start += 1

        if stop_token_ids is not None and any(
            sid in output_ids[0, num_input_tokens : start].tolist() for sid in stop_token_ids
        ):
            acceptance_lengths.append(1)
            break

        block_output_ids = output_ids[:, start : start + block_size].clone()
        noise_embedding = embed_tokens(block_output_ids)

        draft_hidden = draft(
            target_hidden=target_hidden,
            noise_embedding=noise_embedding,
            position_ids=draft_position_ids[
                :, past_key_values_draft.get_seq_length() : start + block_size
            ],
            past_key_values=past_key_values_draft,
            use_cache=True,
        )
        draft_logits = lm_head(draft_hidden[:, -block_size + 1 :, :])
        past_key_values_draft.crop(start)

        block_output_ids[:, 1:] = sample(draft_logits, temperature=0.0)

        cache_position = torch.arange(
            start, start + block_size, device=device, dtype=torch.long
        )
        verify_out = target(
            input_ids=block_output_ids,
            past_key_values=past_key_values_target,
            cache_position=cache_position,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )

        posterior = sample(verify_out.logits, temperature)
        acceptance_length = (
            (block_output_ids[:, 1:] == posterior[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item()
        )
        output_ids[:, start : start + acceptance_length + 1] = block_output_ids[
            :, : acceptance_length + 1
        ]
        output_ids[:, start + acceptance_length + 1] = posterior[:, acceptance_length]
        start += acceptance_length + 1

        past_key_values_target.crop(start)
        target_hidden = extract_context_feature(
            verify_out.hidden_states, draft.target_layer_ids
        )[:, : acceptance_length + 1, :]

        acceptance_lengths.append(acceptance_length + 2)

        if stop_token_ids is not None and any(
            sid in output_ids[0, num_input_tokens:start + 1].tolist() for sid in stop_token_ids
        ):
            break

    output_ids = output_ids[:, :max_length]
    output_ids = output_ids[:, output_ids[0] != mask_token_id]
    if stop_token_ids is not None:
        stop_t = torch.tensor(stop_token_ids, device=output_ids.device)
        idxs = torch.isin(output_ids[0, num_input_tokens:], stop_t).nonzero(as_tuple=True)[0]
        if idxs.numel() > 0:
            output_ids = output_ids[:, : num_input_tokens + idxs[0].item() + 1]

    return {
        "output_ids": output_ids,
        "num_input_tokens": num_input_tokens,
        "num_output_tokens": output_ids.shape[1] - num_input_tokens,
        "acceptance_lengths": acceptance_lengths,
        "first_ar": True,
    }

@torch.inference_mode()
def vlm_spec_generate_multistep(
    target: nn.Module,
    draft: DFlashDraftModel,
    input_ids: torch.LongTensor,
    *,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.Tensor] = None,
    image_grid_thw: Optional[torch.Tensor] = None,
    video_grid_thw: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    max_new_tokens: int = 512,
    stop_token_ids: Optional[list[int]] = None,
    temperature: float = 0.0,
    block_size: Optional[int] = None,
    refinement_steps: int = 1,
    refinement_schedule: str = "cosine",
    lock_pos1: bool = False,
) -> dict:
    target.eval()
    draft.eval()
    device = input_ids.device
    if block_size is None:
        block_size = draft.block_size
    mask_token_id = draft.mask_token_id
    if mask_token_id is None:
        raise ValueError("draft.mask_token_id is not set; pass mask_token_id when building the draft")

    embed_tokens, lm_head = get_qwen3vl_embed_and_head(target)

    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens

    output_ids = torch.full(
        (1, max_length + block_size), mask_token_id, dtype=torch.long, device=device,
    )
    output_ids[:, :num_input_tokens] = input_ids

    past_key_values_target = DynamicCache()
    past_key_values_draft = DynamicCache()

    prefill_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values_target,
        use_cache=True,
        output_hidden_states=True,
        logits_to_keep=1,
        return_dict=True,
    )
    if pixel_values is not None:
        prefill_kwargs["pixel_values"] = pixel_values
    if image_grid_thw is not None:
        prefill_kwargs["image_grid_thw"] = image_grid_thw
    if pixel_values_videos is not None:
        prefill_kwargs["pixel_values_videos"] = pixel_values_videos
    if video_grid_thw is not None:
        prefill_kwargs["video_grid_thw"] = video_grid_thw

    output = target(**prefill_kwargs)

    first_token = sample(output.logits, temperature)
    output_ids[:, num_input_tokens : num_input_tokens + 1] = first_token

    target_hidden = extract_context_feature(output.hidden_states, draft.target_layer_ids)

    draft_position_ids = torch.arange(
        max_length + block_size, device=device, dtype=torch.long
    ).unsqueeze(0)

    num_maskable = block_size - 1
    reveal_schedule = _reveal_schedule(num_maskable, refinement_steps, refinement_schedule)
    effective_steps = len(reveal_schedule)

    acceptance_lengths: list[int] = []
    start = num_input_tokens
    while start < max_length:
        block_output_ids = output_ids[:, start : start + block_size].clone()
        still_masked = torch.ones(num_maskable, dtype=torch.bool, device=device)

        empty_ctx = target_hidden.new_zeros(
            (target_hidden.shape[0], 0, target_hidden.shape[-1])
        )
        for step_idx, n_reveal in enumerate(reveal_schedule):
            noise_embedding = embed_tokens(block_output_ids)
            if step_idx == 0:
                cur_ctx = target_hidden
                cur_pos = draft_position_ids[
                    :, past_key_values_draft.get_seq_length() : start + block_size
                ]
            else:
                cur_ctx = empty_ctx
                cur_pos = draft_position_ids[:, start : start + block_size]
            draft_hidden = draft(
                target_hidden=cur_ctx,
                noise_embedding=noise_embedding,
                position_ids=cur_pos,
                past_key_values=past_key_values_draft,
                use_cache=True,
            )
            draft_logits = lm_head(draft_hidden[:, -num_maskable:, :])
            past_key_values_draft.crop(start)

            probs = F.softmax(draft_logits.float(), dim=-1)
            conf, pred = probs.max(dim=-1)
            conf = conf[0]
            pred = pred[0]

            conf_masked = conf.masked_fill(~still_masked, -1.0)
            if lock_pos1 and step_idx < effective_steps - 1:
                conf_masked[0] = -1.0
            n_actual = min(n_reveal, int(still_masked.sum().item()))
            if n_actual <= 0:
                continue
            topk = torch.topk(conf_masked, k=n_actual)
            reveal_idx = topk.indices
            block_output_ids[0, reveal_idx + 1] = pred[reveal_idx]
            still_masked[reveal_idx] = False

        cache_position = torch.arange(
            start, start + block_size, device=device, dtype=torch.long
        )
        verify_out = target(
            input_ids=block_output_ids,
            past_key_values=past_key_values_target,
            cache_position=cache_position,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )

        posterior = sample(verify_out.logits, temperature)
        acceptance_length = (
            (block_output_ids[:, 1:] == posterior[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item()
        )
        output_ids[:, start : start + acceptance_length + 1] = block_output_ids[
            :, : acceptance_length + 1
        ]
        output_ids[:, start + acceptance_length + 1] = posterior[:, acceptance_length]
        start += acceptance_length + 1

        past_key_values_target.crop(start)
        target_hidden = extract_context_feature(
            verify_out.hidden_states, draft.target_layer_ids
        )[:, : acceptance_length + 1, :]

        acceptance_lengths.append(acceptance_length + 1)

        if stop_token_ids is not None and any(
            sid in output_ids[0, num_input_tokens:start + 1].tolist() for sid in stop_token_ids
        ):
            break

    output_ids = output_ids[:, :max_length]
    output_ids = output_ids[:, output_ids[0] != mask_token_id]
    if stop_token_ids is not None:
        stop_t = torch.tensor(stop_token_ids, device=output_ids.device)
        idxs = torch.isin(output_ids[0, num_input_tokens:], stop_t).nonzero(as_tuple=True)[0]
        if idxs.numel() > 0:
            output_ids = output_ids[:, : num_input_tokens + idxs[0].item() + 1]

    return {
        "output_ids": output_ids,
        "num_input_tokens": num_input_tokens,
        "num_output_tokens": output_ids.shape[1] - num_input_tokens,
        "acceptance_lengths": acceptance_lengths,
        "refinement_steps_requested": refinement_steps,
        "refinement_steps_effective": effective_steps,
        "reveal_schedule": reveal_schedule,
        "refinement_schedule_kind": refinement_schedule,
        "lock_pos1": lock_pos1,
    }

@torch.inference_mode()
def vlm_spec_generate_3d(
    target: nn.Module,
    draft: DFlashDraftModel,
    input_ids: torch.LongTensor,
    *,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.Tensor] = None,
    image_grid_thw: Optional[torch.Tensor] = None,
    video_grid_thw: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    max_new_tokens: int = 512,
    stop_token_ids: Optional[list[int]] = None,
    temperature: float = 0.0,
    block_size: Optional[int] = None,
    prune_keep: Optional[torch.LongTensor] = None,
) -> dict:
    target.eval()
    draft.eval()
    device = input_ids.device
    if block_size is None:
        block_size = draft.block_size
    mask_token_id = draft.mask_token_id
    if mask_token_id is None:
        raise ValueError("draft.mask_token_id is not set; pass mask_token_id when building the draft")

    embed_tokens, lm_head = get_qwen3vl_embed_and_head(target)

    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens

    output_ids = torch.full(
        (1, max_length + block_size), mask_token_id, dtype=torch.long, device=device,
    )
    output_ids[:, :num_input_tokens] = input_ids

    past_key_values_target = DynamicCache()
    past_key_values_draft = DynamicCache()

    prefill_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values_target,
        use_cache=True,
        output_hidden_states=True,
        logits_to_keep=1,
        return_dict=True,
    )
    if pixel_values is not None:
        prefill_kwargs["pixel_values"] = pixel_values
    if image_grid_thw is not None:
        prefill_kwargs["image_grid_thw"] = image_grid_thw
    if pixel_values_videos is not None:
        prefill_kwargs["pixel_values_videos"] = pixel_values_videos
    if video_grid_thw is not None:
        prefill_kwargs["video_grid_thw"] = video_grid_thw

    output = target(**prefill_kwargs)

    first_token = sample(output.logits, temperature)
    output_ids[:, num_input_tokens : num_input_tokens + 1] = first_token

    target_hidden = extract_context_feature(output.hidden_states, draft.target_layer_ids)

    prompt_3d = get_target_3d_position_ids(
        target.vlm if hasattr(target, "vlm") else target,
        input_ids,
        image_grid_thw=image_grid_thw,
        attention_mask=attention_mask,
    )
    last = prompt_3d[:, :, -1:]
    tail_len = max_length + block_size - num_input_tokens
    tail_arange = torch.arange(1, tail_len + 1, device=device).view(1, 1, -1)
    draft_position_ids = torch.cat(
        [prompt_3d, last + tail_arange], dim=-1,
    )

    _poff = 0
    _first_pos = None
    if prune_keep is not None:
        _poff = num_input_tokens - int(prune_keep.numel())
        target_hidden = target_hidden[:, prune_keep, :]
        _first_pos = torch.cat(
            [draft_position_ids[..., prune_keep],
             draft_position_ids[..., num_input_tokens : num_input_tokens + block_size]], dim=-1)

    acceptance_lengths: list[int] = []
    start = num_input_tokens
    while start < max_length:
        block_output_ids = output_ids[:, start : start + block_size].clone()
        noise_embedding = embed_tokens(block_output_ids)

        draft_hidden = draft(
            target_hidden=target_hidden,
            noise_embedding=noise_embedding,
            position_ids=(_first_pos if (_first_pos is not None and past_key_values_draft.get_seq_length() == 0)
                          else draft_position_ids[
                ..., past_key_values_draft.get_seq_length() + _poff : start + block_size
            ]),
            past_key_values=past_key_values_draft,
            use_cache=True,
        )
        draft_logits = lm_head(draft_hidden[:, -block_size + 1 :, :])
        past_key_values_draft.crop(start - _poff)

        block_output_ids[:, 1:] = sample(draft_logits, temperature=0.0)

        cache_position = torch.arange(
            start, start + block_size, device=device, dtype=torch.long
        )
        verify_out = target(
            input_ids=block_output_ids,
            past_key_values=past_key_values_target,
            cache_position=cache_position,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )

        posterior = sample(verify_out.logits, temperature)
        acceptance_length = (
            (block_output_ids[:, 1:] == posterior[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item()
        )
        output_ids[:, start : start + acceptance_length + 1] = block_output_ids[
            :, : acceptance_length + 1
        ]
        output_ids[:, start + acceptance_length + 1] = posterior[:, acceptance_length]
        start += acceptance_length + 1

        past_key_values_target.crop(start)

        target_hidden = extract_context_feature(
            verify_out.hidden_states, draft.target_layer_ids
        )[:, : acceptance_length + 1, :]

        acceptance_lengths.append(acceptance_length + 1)

        if stop_token_ids is not None and any(
            sid in output_ids[0, num_input_tokens:start + 1].tolist() for sid in stop_token_ids
        ):
            break

    output_ids = output_ids[:, :max_length]
    output_ids = output_ids[:, output_ids[0] != mask_token_id]
    if stop_token_ids is not None:
        stop_t = torch.tensor(stop_token_ids, device=output_ids.device)
        idxs = torch.isin(output_ids[0, num_input_tokens:], stop_t).nonzero(as_tuple=True)[0]
        if idxs.numel() > 0:
            output_ids = output_ids[:, : num_input_tokens + idxs[0].item() + 1]

    return {
        "output_ids": output_ids,
        "num_input_tokens": num_input_tokens,
        "num_output_tokens": output_ids.shape[1] - num_input_tokens,
        "acceptance_lengths": acceptance_lengths,
    }

@torch.no_grad()
def warm_start_draft_from_target(
    draft: nn.Module,
    target_layers: list[nn.Module],
    target_layer_ids: list[int],
    verbose: bool = True,
) -> dict:
    n_draft = len(draft.layers)
    if len(target_layer_ids) != n_draft:
        raise ValueError(
            f"draft has {n_draft} layers but target_layer_ids has "
            f"{len(target_layer_ids)} entries; they must match"
        )

    total_copied = 0
    total_skipped = 0
    total_mismatched = 0
    for draft_idx, tgt_idx in enumerate(target_layer_ids):
        dl = draft.layers[draft_idx]
        tl = target_layers[tgt_idx]

        draft_params = dict(dl.named_parameters())
        target_params = dict(tl.named_parameters())

        copied_here = []
        skipped_here = []
        mismatched_here = []
        for name, p_draft in draft_params.items():
            p_tgt = target_params.get(name)
            if p_tgt is None:
                skipped_here.append(name)
                continue
            if p_draft.shape != p_tgt.shape:
                mismatched_here.append(
                    f"{name}: draft{tuple(p_draft.shape)} vs target{tuple(p_tgt.shape)}"
                )
                continue
            p_draft.data.copy_(p_tgt.data.to(p_draft.dtype).to(p_draft.device))
            copied_here.append(name)

        if verbose:
            print(f"[warm_start] draft.layers[{draft_idx}] <- target.layers[{tgt_idx}]: "
                  f"copied={len(copied_here)} skipped={len(skipped_here)} "
                  f"mismatched={len(mismatched_here)}")
            for m in mismatched_here:
                print(f"  MISMATCH: {m}")
            for s in skipped_here:
                print(f"  SKIPPED (not in target): {s}")

        total_copied += len(copied_here)
        total_skipped += len(skipped_here)
        total_mismatched += len(mismatched_here)

    print(f"[warm_start_draft_from_target] total copied={total_copied} "
          f"skipped={total_skipped} mismatched={total_mismatched}")
    return {"copied": total_copied, "skipped": total_skipped,
            "mismatched": total_mismatched}
