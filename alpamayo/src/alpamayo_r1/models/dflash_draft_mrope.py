from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from transformers.cache_utils import Cache

from dflash.model import DFlashDraftModel

def _build_mrope_rotary(config) -> nn.Module:
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding
    return Qwen3VLTextRotaryEmbedding(config)

class DFlashDraftMRoPEModel(DFlashDraftModel):

    def __init__(self, config) -> None:
        super().__init__(config)
        rope_scaling = getattr(config, "rope_scaling", None) or {}
        if "mrope_section" not in rope_scaling:
            rope_scaling = {**rope_scaling, "mrope_section": [24, 20, 20]}
            if "rope_type" not in rope_scaling:
                rope_scaling["rope_type"] = "default"
            config.rope_scaling = rope_scaling
        self.rotary_emb = _build_mrope_rotary(config)

    def forward(
        self,
        position_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        noise_embedding: Optional[torch.Tensor] = None,
        target_hidden: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: bool = False,
        **kwargs,
    ):
        hidden_states = noise_embedding
        target_hidden = self.hidden_norm(self.fc(target_hidden))
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                target_hidden=target_hidden,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        return self.norm(hidden_states)

def build_dflash_draft_mrope_for_qwen3vl(
    target: nn.Module,
    num_draft_layers: int = 1,
    block_size: int = 4,
    mask_token_id: Optional[int] = None,
    target_layer_ids=None,
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
    propagate_mrope_interleaved: bool = False,
) -> DFlashDraftMRoPEModel:
    from alpamayo_r1.models.dflash_draft import build_qwen3_draft_config
    cfg = build_qwen3_draft_config(
        target,
        num_draft_layers=num_draft_layers,
        block_size=block_size,
        mask_token_id=mask_token_id,
        target_layer_ids=target_layer_ids,
    )
    cfg._attn_implementation = attn_implementation
    cfg.dtype = dtype

    target_cfg = target.config.get_text_config() if hasattr(target.config, "get_text_config") \
        else getattr(target.config, "text_config", target.config)
    target_rope_scaling = getattr(target_cfg, "rope_scaling", None)
    if target_rope_scaling and "mrope_section" in target_rope_scaling:
        rs = {
            "rope_type": target_rope_scaling.get("rope_type", "default"),
            "mrope_section": target_rope_scaling["mrope_section"],
        }
        if propagate_mrope_interleaved and "mrope_interleaved" in target_rope_scaling:
            rs["mrope_interleaved"] = target_rope_scaling["mrope_interleaved"]
        cfg.rope_scaling = rs

    draft = DFlashDraftMRoPEModel(cfg)
    return draft.to(dtype=dtype)

class DFlashDraftMRoPE3DModel(DFlashDraftMRoPEModel):

    def __init__(self, config) -> None:
        rope_scaling = getattr(config, "rope_scaling", None) or {}
        if rope_scaling.get("mrope_interleaved", False) is not True:
            rope_scaling = {**rope_scaling, "mrope_interleaved": True}
            if "rope_type" not in rope_scaling:
                rope_scaling["rope_type"] = "default"
            if "mrope_section" not in rope_scaling:
                rope_scaling["mrope_section"] = [24, 20, 20]
            config.rope_scaling = rope_scaling
        super().__init__(config)

    def forward(
        self,
        position_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        noise_embedding: Optional[torch.Tensor] = None,
        target_hidden: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: bool = False,
        **kwargs,
    ):
        if position_ids.dim() != 3 or position_ids.shape[0] != 3:
            raise ValueError(
                f"DFlashDraftMRoPE3DModel requires 3D position_ids of shape "
                f"(3, B, L); got shape {tuple(position_ids.shape)}. Use "
                f"alpamayo_r1.models.dflash_draft.get_target_3d_position_ids "
                f"to compute it."
            )
        return super().forward(
            position_ids=position_ids,
            attention_mask=attention_mask,
            noise_embedding=noise_embedding,
            target_hidden=target_hidden,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **kwargs,
        )

def build_dflash_draft_mrope3d_for_qwen3vl(
    target: nn.Module,
    num_draft_layers: int = 1,
    block_size: int = 4,
    mask_token_id: Optional[int] = None,
    target_layer_ids=None,
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
) -> DFlashDraftMRoPE3DModel:
    from alpamayo_r1.models.dflash_draft import build_qwen3_draft_config
    cfg = build_qwen3_draft_config(
        target,
        num_draft_layers=num_draft_layers,
        block_size=block_size,
        mask_token_id=mask_token_id,
        target_layer_ids=target_layer_ids,
    )
    cfg._attn_implementation = attn_implementation
    cfg.dtype = dtype

    target_cfg = target.config.get_text_config() if hasattr(target.config, "get_text_config") \
        else getattr(target.config, "text_config", target.config)
    target_rope_scaling = getattr(target_cfg, "rope_scaling", None)
    if target_rope_scaling and "mrope_section" in target_rope_scaling:
        cfg.rope_scaling = {
            "rope_type": target_rope_scaling.get("rope_type", "default"),
            "mrope_section": target_rope_scaling["mrope_section"],
            "mrope_interleaved": target_rope_scaling.get("mrope_interleaved", True),
        }

    draft = DFlashDraftMRoPE3DModel(cfg)
    return draft.to(dtype=dtype)
