from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

def build_target_layer_ids(num_target_layers: int, num_features: int):
    if num_features >= num_target_layers:
        return list(range(1, num_target_layers + 1))
    step = num_target_layers / num_features
    return [min(num_target_layers, int(round((i + 1) * step))) for i in range(num_features)]

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * x.to(dt))

class SwiGLU(nn.Module):
    def __init__(self, hidden, inter):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)

def _rope_cos_sin(pos_ids, head_dim, base, device, dtype):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    ang = pos_ids.float().unsqueeze(-1) * inv.view(1, 1, -1)
    emb = torch.cat([ang, ang], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)

def _apply_rope(x, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (x * cos) + (_rotate_half(x) * sin)

class DFlashLlamaLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.h = cfg.hidden_size
        self.nh = cfg.num_attention_heads
        self.hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.q_proj = nn.Linear(self.h, self.nh * self.hd, bias=False)
        self.k_proj = nn.Linear(self.h, self.nh * self.hd, bias=False)
        self.v_proj = nn.Linear(self.h, self.nh * self.hd, bias=False)
        self.o_proj = nn.Linear(self.nh * self.hd, self.h, bias=False)
        self.input_ln = RMSNorm(self.h, cfg.rms_norm_eps)
        self.post_ln = RMSNorm(self.h, cfg.rms_norm_eps)
        self.mlp = SwiGLU(self.h, cfg.intermediate_size)

    def forward(self, hidden, target_hidden, q_cos, q_sin, kctx_cos, kctx_sin):
        B, q_len, _ = hidden.shape
        ctx_len = target_hidden.shape[1]
        res = hidden
        x = self.input_ln(hidden)
        q = self.q_proj(x).view(B, q_len, self.nh, self.hd).transpose(1, 2)
        k_ctx = self.k_proj(target_hidden).view(B, ctx_len, self.nh, self.hd).transpose(1, 2)
        k_noise = self.k_proj(x).view(B, q_len, self.nh, self.hd).transpose(1, 2)
        v_ctx = self.v_proj(target_hidden).view(B, ctx_len, self.nh, self.hd).transpose(1, 2)
        v_noise = self.v_proj(x).view(B, q_len, self.nh, self.hd).transpose(1, 2)
        q = _apply_rope(q, q_cos, q_sin)
        k_ctx = _apply_rope(k_ctx, kctx_cos, kctx_sin)
        k_noise = _apply_rope(k_noise, q_cos, q_sin)
        k = torch.cat([k_ctx, k_noise], dim=2)
        v = torch.cat([v_ctx, v_noise], dim=2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).reshape(B, q_len, -1)
        hidden = res + self.o_proj(attn)
        hidden = hidden + self.mlp(self.post_ln(hidden))
        return hidden

class DFlashLlamaDraft(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.rope_theta = getattr(cfg, "rope_theta", 10000.0)
        self.layers = nn.ModuleList([DFlashLlamaLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.target_layer_ids = cfg.dflash_config["target_layer_ids"]
        self.fc = nn.Linear(len(self.target_layer_ids) * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.hidden_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.block_size = cfg.block_size
        self.mask_token_id = cfg.dflash_config.get("mask_token_id")

    def forward(self, noise_embedding, target_hidden, q_position_ids, ctx_position_ids):
        dev, dt = noise_embedding.device, noise_embedding.dtype
        h = noise_embedding
        tgt = self.hidden_norm(self.fc(target_hidden))
        q_cos, q_sin = _rope_cos_sin(q_position_ids, self.hd, self.rope_theta, dev, dt)
        kc_cos, kc_sin = _rope_cos_sin(ctx_position_ids, self.hd, self.rope_theta, dev, dt)
        for layer in self.layers:
            h = layer(h, tgt, q_cos, q_sin, kc_cos, kc_sin)
        return self.norm(h)

def build_dflash_llama_draft(llama_cfg, num_draft_layers=4, block_size=16,
                             mask_token_id=0, num_target_features=5,
                             target_layer_ids=None, dtype=torch.bfloat16):
    from transformers import LlamaConfig
    if target_layer_ids is None:
        target_layer_ids = build_target_layer_ids(llama_cfg.num_hidden_layers, num_target_features)
    cfg = LlamaConfig(
        hidden_size=llama_cfg.hidden_size,
        intermediate_size=llama_cfg.intermediate_size,
        num_attention_heads=llama_cfg.num_attention_heads,
        num_hidden_layers=num_draft_layers,
        rms_norm_eps=getattr(llama_cfg, "rms_norm_eps", 1e-5),
        vocab_size=llama_cfg.vocab_size,
    )
    cfg.head_dim = llama_cfg.hidden_size // llama_cfg.num_attention_heads
    cfg.rope_theta = getattr(llama_cfg, "rope_theta", 10000.0)
    cfg.num_target_layers = llama_cfg.num_hidden_layers
    cfg.block_size = block_size
    cfg.dflash_config = {"target_layer_ids": target_layer_ids, "mask_token_id": mask_token_id}
    return DFlashLlamaDraft(cfg).to(dtype)
