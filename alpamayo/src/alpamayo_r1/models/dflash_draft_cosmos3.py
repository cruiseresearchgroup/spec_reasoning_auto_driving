from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from transformers import DynamicCache
from transformers.cache_utils import Cache
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from dflash.model import DFlashDraftModel, build_target_layer_ids, extract_context_feature, sample

PAD_ID = 0
IM_END_ID = 11
IMAGE_PAD_ID = 19
MASK_ID = 100
ANCHOR_ID = 135084
COT_START_ID = 135080
COT_END_ID = 135081

def _text_config(target: nn.Module):
    vlm = getattr(target, "vlm", target)
    cfg = vlm.config
    return cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg.text_config

def get_vlm(target: nn.Module) -> nn.Module:
    return getattr(target, "vlm", target)

def build_cosmos3_draft_config(
    target: nn.Module,
    num_draft_layers: int = 2,
    block_size: int = 16,
    mask_token_id: Optional[int] = MASK_ID,
    target_layer_ids: Optional[list[int]] = None,
) -> Qwen3Config:
    tc = _text_config(target)
    rope = dict(getattr(tc, "rope_parameters", None) or {})
    rope_theta = rope.get("rope_theta", getattr(tc, "rope_theta", 1e8))
    cfg = Qwen3Config(
        hidden_size=tc.hidden_size,
        intermediate_size=tc.intermediate_size,
        num_hidden_layers=num_draft_layers,
        num_attention_heads=tc.num_attention_heads,
        num_key_value_heads=tc.num_key_value_heads,
        head_dim=tc.head_dim,
        hidden_act=tc.hidden_act,
        max_position_embeddings=tc.max_position_embeddings,
        rms_norm_eps=tc.rms_norm_eps,
        attention_bias=getattr(tc, "attention_bias", False),
        attention_dropout=0.0,
        vocab_size=tc.vocab_size,
        tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": float(rope_theta)},
        use_sliding_window=False,
        sliding_window=None,
        layer_types=["full_attention"] * num_draft_layers,
    )
    cfg.layer_types = ["full_attention"] * num_draft_layers
    cfg.sliding_window = None
    n_target = tc.num_hidden_layers
    cfg.num_target_layers = n_target
    cfg.block_size = block_size
    if target_layer_ids is None:
        target_layer_ids = build_target_layer_ids(n_target, num_draft_layers)
    cfg.dflash_config = {"target_layer_ids": list(target_layer_ids), "mask_token_id": mask_token_id}
    cfg.cosmos3_mrope_section = list(rope.get("mrope_section", [24, 20, 20]))
    return cfg

def build_dflash_draft_for_cosmos3(
    target: nn.Module,
    num_draft_layers: int = 2,
    block_size: int = 16,
    mask_token_id: Optional[int] = MASK_ID,
    target_layer_ids: Optional[list[int]] = None,
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
) -> DFlashDraftModel:
    cfg = build_cosmos3_draft_config(target, num_draft_layers, block_size, mask_token_id, target_layer_ids)
    cfg._attn_implementation = attn_implementation
    cfg.dtype = dtype
    return DFlashDraftModel(cfg).to(dtype=dtype)

class DFlashDraftCosmos3MRoPEModel(DFlashDraftModel):

    def __init__(self, config) -> None:
        super().__init__(config)
        from transformers.models.cosmos3_edge.configuration_cosmos3_edge import Cosmos3EdgeTextConfig
        from transformers.models.cosmos3_edge.modeling_cosmos3_edge import Cosmos3EdgeTextRotaryEmbedding
        rc = Cosmos3EdgeTextConfig(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": float(config.rope_parameters["rope_theta"]),
                "mrope_section": list(getattr(config, "cosmos3_mrope_section", [24, 20, 20])),
            },
        )
        self.rotary_emb = Cosmos3EdgeTextRotaryEmbedding(rc)

    def forward(self, position_ids, attention_mask=None, noise_embedding=None, target_hidden=None,
                past_key_values=None, use_cache=False, **kwargs):
        if position_ids.dim() != 3 or position_ids.shape[0] != 3:
            raise ValueError(f"DFlashDraftCosmos3MRoPEModel needs (3, B, L) position_ids, got {tuple(position_ids.shape)}")
        hidden_states = noise_embedding
        target_hidden = self.hidden_norm(self.fc(target_hidden))
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states, target_hidden=target_hidden, attention_mask=attention_mask,
                position_ids=position_ids[0], past_key_value=past_key_values, use_cache=use_cache,
                position_embeddings=position_embeddings, **kwargs,
            )
        return self.norm(hidden_states)

def build_dflash_draft_mrope3d_for_cosmos3(
    target: nn.Module,
    num_draft_layers: int = 2,
    block_size: int = 16,
    mask_token_id: Optional[int] = MASK_ID,
    target_layer_ids: Optional[list[int]] = None,
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
) -> DFlashDraftCosmos3MRoPEModel:
    cfg = build_cosmos3_draft_config(target, num_draft_layers, block_size, mask_token_id, target_layer_ids)
    cfg._attn_implementation = attn_implementation
    cfg.dtype = dtype
    return DFlashDraftCosmos3MRoPEModel(cfg).to(dtype=dtype)

def build_draft(target, rope: str, **kw):
    if rope == "1d":
        return build_dflash_draft_for_cosmos3(target, **kw)
    if rope == "3d":
        return build_dflash_draft_mrope3d_for_cosmos3(target, **kw)
    raise ValueError(rope)

def get_cosmos3_embed_and_head(target: nn.Module) -> tuple[nn.Embedding, nn.Linear]:
    vlm = get_vlm(target)
    return vlm.model.language_model.embed_tokens, vlm.lm_head

def get_target_3d_position_ids_cosmos3(
    target: nn.Module,
    input_ids: torch.Tensor,
    image_grid_thw: Optional[torch.Tensor],
    mm_token_type_ids: Optional[torch.Tensor],
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    vlm = get_vlm(target)
    B, T = input_ids.shape
    if image_grid_thw is None or mm_token_type_ids is None:
        p = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, -1)
        return p.unsqueeze(0).expand(3, -1, -1).contiguous()
    if image_grid_thw.dim() == 3:
        image_grid_thw = image_grid_thw.reshape(-1, 3)
    pos, _ = vlm.model.get_rope_index(
        input_ids, mm_token_type_ids=mm_token_type_ids, image_grid_thw=image_grid_thw,
        video_grid_thw=None, attention_mask=attention_mask,
    )
    return pos

def load_draft_checkpoint(path: str, map_location="cpu") -> dict:
    from alpamayo_r1.models.hf_ckpt import resolve_checkpoint
    path = resolve_checkpoint(path)
    raw = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        return raw
    return {"state_dict": raw}

@torch.inference_mode()
def vlm_spec_generate_cosmos3(
    target: nn.Module,
    draft: DFlashDraftModel,
    inputs: dict,
    *,
    max_new_tokens: int = 256,
    stop_token_ids: Optional[list[int]] = None,
    temperature: float = 0.0,
    block_size: Optional[int] = None,
    rope: str = "1d",
    block_token_ranges: Optional[list[tuple[int, int]]] = None,
) -> dict:
    vlm = get_vlm(target)
    vlm.eval(); draft.eval()
    input_ids = inputs["input_ids"]
    device = input_ids.device
    if block_size is None:
        block_size = draft.block_size
    mask_token_id = draft.mask_token_id
    embed_tokens, lm_head = get_cosmos3_embed_and_head(vlm)
    if stop_token_ids is None:
        stop_token_ids = [ANCHOR_ID, IM_END_ID]

    def _mask(logits):
        if block_token_ranges:
            for lo, hi in block_token_ranges:
                logits[..., lo:hi] = -torch.inf
        return logits

    T0 = input_ids.shape[1]
    max_length = T0 + max_new_tokens
    output_ids = torch.full((1, max_length + block_size), mask_token_id, dtype=torch.long, device=device)
    output_ids[:, :T0] = input_ids
    kv_t = DynamicCache(config=vlm.config.get_text_config())
    kv_d = DynamicCache()

    prefill = dict(input_ids=input_ids, attention_mask=inputs.get("attention_mask"),
                   past_key_values=kv_t, use_cache=True, output_hidden_states=True,
                   logits_to_keep=1, return_dict=True)
    for k in ("pixel_values", "image_grid_thw", "mm_token_type_ids"):
        if inputs.get(k) is not None:
            prefill[k] = inputs[k]
    import time as _time
    _t0 = _time.perf_counter()
    out = vlm(**prefill)
    first = sample(_mask(out.logits), temperature)
    output_ids[:, T0:T0 + 1] = first
    target_hidden = extract_context_feature(out.hidden_states, draft.target_layer_ids)
    rope_deltas = vlm.model.rope_deltas
    if device.type == "cuda": torch.cuda.synchronize(device)
    prefill_s = _time.perf_counter() - _t0

    if rope == "3d":
        prompt_3d = get_target_3d_position_ids_cosmos3(
            vlm, input_ids, inputs.get("image_grid_thw"), inputs.get("mm_token_type_ids"),
            inputs.get("attention_mask"))
        tail = torch.arange(1, max_length + block_size - T0 + 1, device=device).view(1, 1, -1)
        dpos = torch.cat([prompt_3d, prompt_3d[:, :, -1:] + tail], dim=-1)
    else:
        dpos = torch.arange(max_length + block_size, device=device).unsqueeze(0)

    acc = []
    start = T0
    while start < max_length:
        blk = output_ids[:, start:start + block_size].clone()
        noise = embed_tokens(blk)
        cur = kv_d.get_seq_length()
        d_hidden = draft(target_hidden=target_hidden, noise_embedding=noise,
                         position_ids=dpos[..., cur:start + block_size],
                         past_key_values=kv_d, use_cache=True)
        d_logits = lm_head(d_hidden[:, -block_size + 1:, :])
        kv_d.crop(start)
        blk[:, 1:] = sample(d_logits, 0.0)

        pos = torch.arange(start, start + block_size, device=device).view(1, 1, -1).expand(3, 1, -1) + rope_deltas.view(1, 1, 1)
        v = vlm(input_ids=blk, position_ids=pos, past_key_values=kv_t, use_cache=True,
                output_hidden_states=True, return_dict=True)
        post = sample(_mask(v.logits), temperature)
        n_acc = int((blk[:, 1:] == post[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item())
        output_ids[:, start:start + n_acc + 1] = blk[:, :n_acc + 1]
        output_ids[:, start + n_acc + 1] = post[:, n_acc]
        start += n_acc + 1
        kv_t.crop(start)
        target_hidden = extract_context_feature(v.hidden_states, draft.target_layer_ids)[:, :n_acc + 1, :]
        acc.append(n_acc + 1)
        gen = output_ids[0, T0:start + 1].tolist()
        if any(s in gen for s in stop_token_ids):
            break

    output_ids = output_ids[:, :max_length]
    output_ids = output_ids[:, output_ids[0] != mask_token_id]
    stop_t = torch.tensor(stop_token_ids, device=device)
    idx = torch.isin(output_ids[0, T0:], stop_t).nonzero(as_tuple=True)[0]
    if idx.numel() > 0:
        output_ids = output_ids[:, :T0 + int(idx[0].item()) + 1]
    return {"output_ids": output_ids, "num_input_tokens": T0,
            "num_output_tokens": output_ids.shape[1] - T0,
            "acceptance_lengths": acc, "n_iters": len(acc), "prefill_s": prefill_s}

@torch.inference_mode()
def vlm_ar_generate_cosmos3(
    target: nn.Module,
    inputs: dict,
    *,
    max_new_tokens: int = 256,
    stop_token_ids: Optional[list[int]] = None,
    temperature: float = 0.0,
    block_token_ranges: Optional[list[tuple[int, int]]] = None,
) -> dict:
    vlm = get_vlm(target); vlm.eval()
    input_ids = inputs["input_ids"]; device = input_ids.device
    if stop_token_ids is None:
        stop_token_ids = [ANCHOR_ID, IM_END_ID]

    def _mask(logits):
        if block_token_ranges:
            for lo, hi in block_token_ranges:
                logits[..., lo:hi] = -torch.inf
        return logits

    T0 = input_ids.shape[1]
    kv_t = DynamicCache(config=vlm.config.get_text_config())
    prefill = dict(input_ids=input_ids, attention_mask=inputs.get("attention_mask"),
                   past_key_values=kv_t, use_cache=True, logits_to_keep=1, return_dict=True)
    for k in ("pixel_values", "image_grid_thw", "mm_token_type_ids"):
        if inputs.get(k) is not None:
            prefill[k] = inputs[k]
    import time as _time
    _t0 = _time.perf_counter()
    out = vlm(**prefill)
    rope_deltas = vlm.model.rope_deltas
    tok = sample(_mask(out.logits), temperature)
    if device.type == "cuda": torch.cuda.synchronize(device)
    prefill_s = _time.perf_counter() - _t0
    gen = [int(tok[0, 0])]
    pos_i = T0
    while len(gen) < max_new_tokens and gen[-1] not in stop_token_ids:
        pos = torch.full((3, 1, 1), pos_i, device=device, dtype=torch.long) + rope_deltas.view(1, 1, 1)
        o = vlm(input_ids=tok.view(1, 1), position_ids=pos, past_key_values=kv_t, use_cache=True, return_dict=True)
        tok = sample(_mask(o.logits), temperature)
        gen.append(int(tok[0, 0])); pos_i += 1
    out_ids = torch.cat([input_ids, torch.tensor(gen, device=device).view(1, -1)], dim=1)
    return {"output_ids": out_ids, "num_input_tokens": T0, "num_output_tokens": len(gen), "prefill_s": prefill_s}
