from __future__ import annotations

from typing import Dict
import torch

_LANG_SUBTREES = ("embed_tokens", "layers", "norm", "rotary_emb")

def _remap_key_4_49_to_4_57(k: str) -> str:
    if k.startswith("autovla.vlm.visual."):
        return "autovla.vlm.model.visual." + k[len("autovla.vlm.visual."):]
    if k.startswith("autovla.vlm.model."):
        rest = k[len("autovla.vlm.model."):]
        head = rest.split(".", 1)[0]
        if head in _LANG_SUBTREES:
            return "autovla.vlm.model.language_model." + rest
    return k

def _ckpt_is_old_layout(sd: Dict[str, torch.Tensor]) -> bool:
    old = any(k.startswith("autovla.vlm.visual.") for k in sd)
    new = any(k.startswith("autovla.vlm.model.visual.") for k in sd)
    return old and not new

def _target_is_new_layout(target_model) -> bool:
    tk = target_model.state_dict().keys()
    return any(k.startswith("autovla.vlm.model.visual.") for k in tk)

def safe_load_pdms_state_dict(target_model, ckpt_path: str, strict: bool = False, verbose: bool = True):
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw["state_dict"] if "state_dict" in raw else raw
    if _ckpt_is_old_layout(sd) and _target_is_new_layout(target_model):
        sd = {_remap_key_4_49_to_4_57(k): v for k, v in sd.items()}
    result = target_model.load_state_dict(sd, strict=strict)
    if verbose:
        n_miss = len(getattr(result, "missing_keys", []))
        n_unex = len(getattr(result, "unexpected_keys", []))
        applied = len(set(sd.keys()) & set(target_model.state_dict().keys()))
        print(f"[safe_load_pdms] {ckpt_path.split('/')[-1]}: "
              f"applied={applied}/{len(sd)} missing={n_miss} unexpected={n_unex}", flush=True)
    return result
