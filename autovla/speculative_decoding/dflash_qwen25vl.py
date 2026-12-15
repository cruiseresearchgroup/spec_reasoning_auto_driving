from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F
from typing import Optional, Tuple
from transformers import DynamicCache
from transformers.cache_utils import Cache

def build_target_layer_ids(num_target_layers: int, num_draft_layers: int):
    if num_draft_layers == 1:
        return [num_target_layers // 2]
    start = 1
    end = num_target_layers - 3
    span = end - start
    return [
        int(round(start + (i * span) / (num_draft_layers - 1)))
        for i in range(num_draft_layers)
    ]

def extract_context_feature(
    hidden_states: list[torch.Tensor],
    layer_ids: list[int],
) -> torch.Tensor:
    offset = 1
    selected = [hidden_states[layer_id + offset] for layer_id in layer_ids]
    return torch.cat(selected, dim=-1)

def get_embed_and_head(target_model):
    embed_tokens = target_model.get_input_embeddings()
    lm_head = target_model.get_output_embeddings()
    if lm_head is None:
        lm_head = target_model.lm_head
    return embed_tokens, lm_head

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    mrope_section = mrope_section * 2
    cos = torch.cat(
        [m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1
    ).unsqueeze(unsqueeze_dim)
    sin = torch.cat(
        [m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1
    ).unsqueeze(unsqueeze_dim)

    q_len = q.size(-2)
    q_embed = (q * cos[..., -q_len:, :]) + (rotate_half(q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

class Qwen25DFlashAttention(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, num_key_value_heads,
                 head_dim, mrope_section, attention_bias=True, attention_dropout=0.0,
                 rms_norm_eps=1e-6, layer_idx=0):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = head_dim
        self.num_heads = num_attention_heads
        self.num_kv_heads = num_key_value_heads
        self.num_kv_groups = num_attention_heads // num_key_value_heads
        self.scaling = head_dim ** -0.5
        self.attention_dropout = attention_dropout
        self.mrope_section = mrope_section

        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=attention_bias)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=attention_bias)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=attention_bias)
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)

        self.q_norm = nn.RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = nn.RMSNorm(head_dim, eps=rms_norm_eps)

    def forward(self, hidden_states, target_hidden, position_embeddings,
                attention_mask=None, past_key_values=None, cache_position=None,
                **kwargs):
        bsz, q_len = hidden_states.shape[:2]
        ctx_len = target_hidden.shape[1]

        q = self.q_proj(hidden_states)
        q = q.view(bsz, q_len, self.num_heads, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)

        k_ctx = self.k_proj(target_hidden)
        k_noise = self.k_proj(hidden_states)
        v_ctx = self.v_proj(target_hidden)
        v_noise = self.v_proj(hidden_states)

        k = torch.cat([k_ctx, k_noise], dim=1).view(bsz, ctx_len + q_len, self.num_kv_heads, self.head_dim)
        v = torch.cat([v_ctx, v_noise], dim=1).view(bsz, ctx_len + q_len, self.num_kv_heads, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = position_embeddings
        q, k = apply_multimodal_rotary_pos_emb(q, k, cos, sin, self.mrope_section)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            k, v = past_key_values.update(k, v, self.layer_idx, cache_kwargs)

        if self.num_kv_groups > 1:
            k = k.unsqueeze(2).expand(-1, -1, self.num_kv_groups, -1, -1).reshape(bsz, self.num_heads, -1, self.head_dim)
            v = v.unsqueeze(2).expand(-1, -1, self.num_kv_groups, -1, -1).reshape(bsz, self.num_heads, -1, self.head_dim)

        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=0.0 if not self.training else self.attention_dropout,
            scale=self.scaling,
        )

        attn_output = attn_output.transpose(1, 2).reshape(bsz, q_len, -1)
        return self.o_proj(attn_output)

class Qwen25DFlashDecoderLayer(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, num_key_value_heads,
                 head_dim, intermediate_size, mrope_section,
                 attention_bias=True, attention_dropout=0.0,
                 rms_norm_eps=1e-6, layer_idx=0):
        super().__init__()
        self.self_attn = Qwen25DFlashAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            mrope_section=mrope_section,
            attention_bias=attention_bias,
            attention_dropout=attention_dropout,
            rms_norm_eps=rms_norm_eps,
            layer_idx=layer_idx,
        )
        self.mlp = nn.Sequential()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        self.input_layernorm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)

    def forward(self, hidden_states, target_hidden, position_embeddings,
                attention_mask=None, past_key_value=None, cache_position=None,
                **kwargs):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            target_hidden=target_hidden,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_value,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        gate = F.silu(self.gate_proj(hidden_states))
        hidden_states = self.down_proj(gate * self.up_proj(hidden_states))
        hidden_states = residual + hidden_states

        return hidden_states

class DFlashDraftQwen25VL(nn.Module):
    def __init__(
        self,
        hidden_size: int = 2048,
        num_draft_layers: int = 3,
        num_target_layers: int = 36,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 2,
        intermediate_size: int = 11008,
        block_size: int = 8,
        mask_token_id: int = 151643,
        target_layer_ids: list[int] | None = None,
        mrope_section: list[int] | None = None,
        rope_theta: float = 1000000.0,
        max_position_embeddings: int = 32768,
        rms_norm_eps: float = 1e-6,
        attention_bias: bool = True,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.block_size = block_size
        self.mask_token_id = mask_token_id
        self.mrope_section = mrope_section or [16, 24, 24]
        head_dim = hidden_size // num_attention_heads

        if target_layer_ids is not None:
            self.target_layer_ids = target_layer_ids
        else:
            self.target_layer_ids = build_target_layer_ids(num_target_layers, num_draft_layers)

        self.fc = nn.Linear(len(self.target_layer_ids) * hidden_size, hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)

        self.layers = nn.ModuleList([
            Qwen25DFlashDecoderLayer(
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                num_key_value_heads=num_key_value_heads,
                head_dim=head_dim,
                intermediate_size=intermediate_size,
                mrope_section=self.mrope_section,
                attention_bias=attention_bias,
                rms_norm_eps=rms_norm_eps,
                layer_idx=i,
            )
            for i in range(num_draft_layers)
        ])

        self.norm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)

        self._build_rotary_emb(rope_theta, max_position_embeddings, head_dim)
        self.head_dim = head_dim

    def _build_rotary_emb(self, rope_theta, max_position_embeddings, head_dim):
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLRotaryEmbedding
        from transformers import Qwen2_5_VLConfig

        rotary_config = Qwen2_5_VLConfig(
            hidden_size=self.hidden_size,
            num_attention_heads=self.hidden_size // head_dim,
            rope_theta=rope_theta,
            max_position_embeddings=max_position_embeddings,
            rope_scaling={
                "rope_type": "default",
                "mrope_section": self.mrope_section,
            },
        )
        self.rotary_emb = Qwen2_5_VLRotaryEmbedding(rotary_config)

    def forward(
        self,
        target_hidden: torch.Tensor,
        noise_embedding: torch.Tensor,
        position_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = noise_embedding
        target_hidden = self.hidden_norm(self.fc(target_hidden))

        if position_ids.dim() == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        ctx_len = target_hidden.shape[1]
        total_new = ctx_len + noise_embedding.shape[1]
        if past_key_values is not None:
            cache_start = past_key_values.get_seq_length()
        else:
            cache_start = 0
        cache_position = torch.arange(
            cache_start, cache_start + total_new,
            device=hidden_states.device, dtype=torch.long,
        )

        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                target_hidden=target_hidden,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=past_key_values if use_cache else None,
                cache_position=cache_position if use_cache else None,
                **kwargs,
            )

        return self.norm(hidden_states)

    @property
    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    @property
    def num_trainable_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def build_dflash_draft(
    target_model,
    num_draft_layers: int = 3,
    block_size: int = 8,
    mask_token_id: int = 151643,
    target_layer_ids: list[int] | None = None,
    warm_start: bool = False,
    warm_start_layers: list[int] | None = None,
) -> DFlashDraftQwen25VL:
    config = target_model.config

    rope_scaling = getattr(config, "rope_scaling", None)
    mrope_section = None
    if rope_scaling and "mrope_section" in rope_scaling:
        mrope_section = rope_scaling["mrope_section"]

    draft = DFlashDraftQwen25VL(
        hidden_size=config.hidden_size,
        num_draft_layers=num_draft_layers,
        num_target_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        intermediate_size=config.intermediate_size,
        block_size=block_size,
        mask_token_id=mask_token_id,
        target_layer_ids=target_layer_ids,
        mrope_section=mrope_section,
        rope_theta=getattr(config, "rope_theta", 1000000.0),
        max_position_embeddings=getattr(config, "max_position_embeddings", 32768),
        rms_norm_eps=config.rms_norm_eps,
        attention_bias=getattr(config, "attention_bias", True),
    )

    if warm_start:
        _warm_start_from_target(draft, target_model, warm_start_layers)

    print(f"[DFlash] Built draft: {num_draft_layers} layers, block_size={block_size}, "
          f"target_layer_ids={draft.target_layer_ids}, "
          f"mrope_section={draft.mrope_section}, "
          f"params={draft.num_parameters/1e6:.1f}M, "
          f"warm_start={warm_start}")

    return draft

def _warm_start_from_target(draft, target_model, warm_start_layers=None):
    text_stack = getattr(target_model.model, "language_model", target_model.model)
    target_layers = text_stack.layers
    num_target = len(target_layers)
    num_draft = len(draft.layers)

    if warm_start_layers is None:
        warm_start_layers = draft.target_layer_ids[:num_draft]
        if len(warm_start_layers) < num_draft:
            warm_start_layers = build_target_layer_ids(num_target, num_draft)

    copied = 0
    for draft_idx, target_idx in enumerate(warm_start_layers[:num_draft]):
        if target_idx >= num_target:
            print(f"  [warm_start] Skipping draft layer {draft_idx}: target layer {target_idx} out of range")
            continue

        src = target_layers[target_idx]
        dst = draft.layers[draft_idx]

        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            src_proj = getattr(src.self_attn, proj)
            dst_proj = getattr(dst.self_attn, proj)
            dst_proj.weight.data.copy_(src_proj.weight.data)
            if src_proj.bias is not None and dst_proj.bias is not None:
                dst_proj.bias.data.copy_(src_proj.bias.data)

        for proj in ["gate_proj", "up_proj", "down_proj"]:
            src_proj = getattr(src.mlp, proj)
            dst_proj = getattr(dst, proj)
            dst_proj.weight.data.copy_(src_proj.weight.data)

        dst.input_layernorm.weight.data.copy_(src.input_layernorm.weight.data)
        dst.post_attention_layernorm.weight.data.copy_(src.post_attention_layernorm.weight.data)

        copied += 1

    draft.norm.weight.data.copy_(text_stack.norm.weight.data)

    print(f"  [warm_start] Copied {copied}/{num_draft} layers from target")

def load_draft_checkpoint(draft, checkpoint_path, device="cpu"):
    try:
        from .hf_ckpt import resolve_checkpoint
    except ImportError:
        from hf_ckpt import resolve_checkpoint
    checkpoint_path = resolve_checkpoint(checkpoint_path)
    if checkpoint_path.endswith(".safetensors"):
        from safetensors.torch import load_file
        loaded = load_file(checkpoint_path, device=str(device))
    else:
        loaded = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if isinstance(loaded, dict) and "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
        state_dict = loaded["state_dict"]
    else:
        state_dict = loaded

    msg = draft.load_state_dict(state_dict, strict=False)
    print(f"  [load] Loaded draft: missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}")
    if len(msg.missing_keys) > 0 or len(msg.unexpected_keys) > 0:
        print(f"    first missing: {msg.missing_keys[:3]}")
        print(f"    first unexpected: {msg.unexpected_keys[:3]}")
    return msg

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading Qwen2.5-VL-3B target...")
    from transformers import Qwen2_5_VLForConditionalGeneration
    target = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "/path/to/workspace/models/Qwen2.5-VL-3B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map=device,
    )

    print("\n=== Random init ===")
    draft = build_dflash_draft(target, num_draft_layers=3, block_size=8)
    draft = draft.to(torch.bfloat16).to(device)

    print("\n=== Warm start ===")
    draft_warm = build_dflash_draft(target, num_draft_layers=3, block_size=8, warm_start=True)
    draft_warm = draft_warm.to(torch.bfloat16).to(device)

    print("\n=== Forward test ===")
    embed_tokens, lm_head = get_embed_and_head(target)
    ctx = torch.randn(1, 100, 2048 * 3, device=device, dtype=torch.bfloat16)
    noise = torch.randn(1, 8, 2048, device=device, dtype=torch.bfloat16)
    pos_1d = torch.arange(108, device=device).unsqueeze(0)
    pos = pos_1d.unsqueeze(0).expand(3, -1, -1)

    with torch.no_grad():
        out = draft(target_hidden=ctx, noise_embedding=noise, position_ids=pos)
        logits = lm_head(out)
    print(f"Output: {out.shape}, Logits: {logits.shape}")
    print("Done!")
