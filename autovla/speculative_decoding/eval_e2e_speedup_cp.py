import sys
from pathlib import Path

import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import speculative_decoding.eval_e2e_speedup as base

@torch.no_grad()
def autoregressive_generate(vlm, input_ids, visual_kwargs, max_new_tokens=512):
    eos_id = 151645
    past = DynamicCache()
    out = vlm(input_ids=input_ids, past_key_values=past, use_cache=True, return_dict=True, **visual_kwargs)
    plen = input_ids.shape[1]
    tok = out.logits[:, -1:, :].argmax(dim=-1)
    generated = [tok.squeeze()]
    for step in range(max_new_tokens - 1):
        if tok.item() == eos_id:
            break
        cp = torch.tensor([plen + step + 1], device=input_ids.device)
        out = vlm(input_ids=tok, past_key_values=past, cache_position=cp, use_cache=True, return_dict=True)
        tok = out.logits[:, -1:, :].argmax(dim=-1)
        generated.append(tok.squeeze())
    return torch.stack(generated)

base.autoregressive_generate = autoregressive_generate

if __name__ == "__main__":
    base.main()
