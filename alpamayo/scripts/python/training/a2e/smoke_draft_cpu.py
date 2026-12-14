import json, sys, torch, types
from alpamayo2_edge.config import Alpamayo2EdgeConfig, normalize_checkpoint_config
from alpamayo_r1.models.dflash_draft_cosmos3 import (
    build_dflash_draft_for_cosmos3, build_dflash_draft_mrope3d_for_cosmos3, MASK_ID)
from transformers import DynamicCache

mp = sys.argv[1]
cfg = Alpamayo2EdgeConfig(**normalize_checkpoint_config(json.load(open(f"{mp}/config.json"))))
fake = types.SimpleNamespace(config=cfg.vlm_config)
for rope, build in (("1d", build_dflash_draft_for_cosmos3), ("3d", build_dflash_draft_mrope3d_for_cosmos3)):
    for L in (2, 3):
        d = build(fake, num_draft_layers=L, block_size=16, mask_token_id=MASK_ID, target_layer_ids=None, dtype=torch.float32)
        n = sum(p.numel() for p in d.parameters())
        ctx, bs, H = 40, 16, 2048
        th = torch.randn(1, ctx, len(d.target_layer_ids) * H)
        noise = torch.randn(1, bs, H)
        if rope == "1d":
            pos = torch.arange(ctx + bs).unsqueeze(0)
        else:
            pos = torch.arange(ctx + bs).view(1, 1, -1).expand(3, 1, -1).clone(); pos[1, :, :20] = 0
        kv = DynamicCache()
        out = d(target_hidden=th, noise_embedding=noise, position_ids=pos, past_key_values=kv, use_cache=True)
        kv.crop(ctx)
        out2 = d(target_hidden=th[:, :1], noise_embedding=noise, position_ids=pos[..., ctx - 1: ctx + bs], past_key_values=kv, use_cache=True)
        print(f"{rope} L{L}: params={n/1e6:.1f}M tlids={d.target_layer_ids} out={tuple(out.shape)} out2={tuple(out2.shape)} kv={kv.get_seq_length()} act={d.config.hidden_act} theta={d.config.rope_parameters}")
print("SMOKE_OK")
