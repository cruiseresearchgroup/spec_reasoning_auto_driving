from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import PreTrainedModel
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextDecoderLayer,
    Qwen3VLTextRMSNorm,
    Qwen3VLTextRotaryEmbedding,
)

class ARDraftConfig(Qwen3Config):
    model_type = "ar_draft_eagle3"

    def __init__(self, *, target_layer_ids: Optional[list[int]] = None, **kwargs):
        super().__init__(**kwargs)
        self.target_layer_ids = list(target_layer_ids) if target_layer_ids else [-1]

class ARDraftModel(PreTrainedModel):

    config_class = ARDraftConfig
    _no_split_modules = ["Qwen3VLTextDecoderLayer"]
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flash_attn_2 = True
    _supports_cache_class = True

    def __init__(self, config: ARDraftConfig):
        super().__init__(config)
        self.config = config
        self.target_layer_ids = list(config.target_layer_ids)
        n_ctx = len(self.target_layer_ids)

        self.input_proj = nn.Linear(
            (1 + n_ctx) * config.hidden_size, config.hidden_size, bias=False
        )
        self.input_norm = Qwen3VLTextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        self.layers = nn.ModuleList([
            Qwen3VLTextDecoderLayer(config, i)
            for i in range(config.num_hidden_layers)
        ])
        self.final_norm = Qwen3VLTextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.rotary_emb = Qwen3VLTextRotaryEmbedding(config)

    def forward(
        self,
        input_embeds: torch.Tensor,
        context_hidden: torch.Tensor | list[torch.Tensor],
        position_ids: torch.LongTensor,
        past_key_values: Optional[DynamicCache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        if isinstance(context_hidden, torch.Tensor):
            ctx_list = [context_hidden]
        else:
            ctx_list = list(context_hidden)
        if len(ctx_list) != len(self.target_layer_ids):
            raise ValueError(
                f"got {len(ctx_list)} context hiddens, expected "
                f"{len(self.target_layer_ids)} (one per target_layer_ids entry)"
            )

        fused = torch.cat([input_embeds, *ctx_list], dim=-1)
        hidden = self.input_norm(self.input_proj(fused))

        position_embeddings = self.rotary_emb(hidden, position_ids)
        for layer in self.layers:
            out = layer(
                hidden,
                attention_mask=None,
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
            hidden = out[0] if isinstance(out, tuple) else out
        return self.final_norm(hidden)

def build_ar_draft_for_qwen3vl(
    target,
    num_draft_layers: int,
    target_layer_ids: Optional[list[int]] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> ARDraftModel:
    vlm_cfg = target.vlm.config if hasattr(target, "vlm") else target.config
    target_text_cfg = vlm_cfg.get_text_config()
    draft_cfg_dict = target_text_cfg.to_dict()
    draft_cfg_dict["num_hidden_layers"] = num_draft_layers
    draft_cfg_dict["_attn_implementation"] = "sdpa"

    target_rope_scaling = getattr(target_text_cfg, "rope_scaling", None) or {}
    draft_cfg_dict["rope_scaling"] = {
        "rope_type": target_rope_scaling.get("rope_type", "default"),
        "mrope_section": target_rope_scaling.get("mrope_section", [24, 20, 20]),
    }

    n_target = target_text_cfg.num_hidden_layers
    if target_layer_ids is None:
        target_layer_ids = [n_target - 1]
    target_layer_ids = [i if i >= 0 else n_target + i for i in target_layer_ids]
    draft_cfg_dict["target_layer_ids"] = target_layer_ids

    config = ARDraftConfig(**draft_cfg_dict)
    model = ARDraftModel(config)
    return model.to(dtype=dtype)

@torch.no_grad()
def warm_start_ar_draft_from_target(
    draft: ARDraftModel,
    target_layers: list[nn.Module],
    layer_ids: list[int],
    verbose: bool = True,
) -> dict:
    if len(draft.layers) != len(layer_ids):
        raise ValueError(
            f"draft has {len(draft.layers)} layers but layer_ids has "
            f"{len(layer_ids)} entries"
        )
    copied = skipped = mismatched = 0
    for draft_idx, tgt_idx in enumerate(layer_ids):
        dl, tl = draft.layers[draft_idx], target_layers[tgt_idx]
        dp, tp = dict(dl.named_parameters()), dict(tl.named_parameters())
        cc, ss, mm = [], [], []
        for name, p_d in dp.items():
            p_t = tp.get(name)
            if p_t is None:
                ss.append(name); continue
            if p_d.shape != p_t.shape:
                mm.append(name); continue
            p_d.data.copy_(p_t.data.to(p_d.dtype).to(p_d.device))
            cc.append(name)
        if verbose:
            print(f"[ar-eagle warm_start] draft.layers[{draft_idx}] <- target.layers"
                  f"[{tgt_idx}]: copied={len(cc)} skipped={len(ss)} mismatched={len(mm)}")
        copied += len(cc); skipped += len(ss); mismatched += len(mm)
    print(f"[warm_start_ar_draft_from_target] copied={copied} skipped={skipped} "
          f"mismatched={mismatched}")
    return {"copied": copied, "skipped": skipped, "mismatched": mismatched}

def _wrap_ar_ckpt(state_dict, num_draft_layers: int,
                   target_layer_ids: list[int]) -> dict:
    return {
        "state_dict": state_dict,
        "num_draft_layers": num_draft_layers,
        "target_layer_ids": list(target_layer_ids),
        "kind": "ar_draft_eagle3",
    }

def load_ar_draft_checkpoint(path: str, map_location=None) -> dict:
    from alpamayo_r1.models.hf_ckpt import resolve_checkpoint
    path = resolve_checkpoint(path)
    obj = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(obj, dict) and "state_dict" in obj:
        if "target_layer_ids" not in obj and "target_layer_idx" in obj:
            obj["target_layer_ids"] = [obj.pop("target_layer_idx")]
        return obj
    return {"state_dict": obj, "num_draft_layers": None,
            "target_layer_ids": None, "kind": "ar_draft_eagle3"}
