from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/path/to/workspace/code/alpamayo15_repo/src")
sys.path.insert(0, "/path/to/workspace/code/alpamayo_repo/src")
sys.path.insert(0, "/path/to/workspace/code/dflash")

from alpamayo1_5.config import Alpamayo1_5Config
Alpamayo1_5Config.has_no_defaults_at_init = True
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from alpamayo1_5 import helper

_QWEN_VL_2B_LOCAL = os.environ.get("PROCESSOR_PATH", "/path/to/workspace/models/Qwen3-VL-2B-Instruct")
if os.path.isdir(_QWEN_VL_2B_LOCAL):
    helper.BASE_PROCESSOR_NAME = _QWEN_VL_2B_LOCAL

from alpamayo_r1.models.dflash_draft import (
    build_dflash_draft_for_qwen3vl,
    build_target_layer_ids,
    vlm_spec_generate,
    vlm_spec_generate_3d,
    vlm_spec_generate_ctxwin,
    build_dflash_draft_from_hf_dir,
    load_draft_checkpoint,
)
import functools
from alpamayo_r1.models.dflash_draft_mrope import build_dflash_draft_mrope3d_for_qwen3vl

DEFAULT_STOP_TOKENS = [155681, 151645]

VISION_PAD = 151655
import random as _random

def make_prune_keep(input_ids, strategy, rng, device):
    if not strategy or strategy == "none":
        return None
    kind, r = strategy.split("_"); r = float(r)
    ids = input_ids.view(-1).tolist()
    vis = [i for i, t in enumerate(ids) if t == VISION_PAD]
    k = int(round(r * len(vis)))
    if kind == "random":
        keep_vis = set(rng.sample(vis, k))
    elif kind == "stride":
        n = len(vis); step = n / max(k, 1)
        keep_vis = {vis[min(n - 1, int(j * step))] for j in range(k)} if k > 0 else set()
    else:
        raise ValueError(strategy)
    keep = [i for i, t in enumerate(ids) if t != VISION_PAD or i in keep_vis]
    return torch.tensor(keep, dtype=torch.long, device=device)

def build_inputs(clip_path, device):
    clip = torch.load(clip_path, weights_only=False, map_location="cpu")
    out = {"input_ids": clip["prompt_input_ids"].to(device)}
    if out["input_ids"].dim() == 1:
        out["input_ids"] = out["input_ids"].unsqueeze(0)
    out["attention_mask"] = torch.ones_like(out["input_ids"], device=device)
    if "pixel_values" in clip:
        out["pixel_values"] = clip["pixel_values"].to(torch.bfloat16).to(device)
    if "image_grid_thw" in clip:
        g = clip["image_grid_thw"].to(device)
        out["image_grid_thw"] = g.reshape(-1, 3) if g.dim() == 3 else g
    return out

@torch.inference_mode()
def ar_generate(target_vlm, inputs, max_new_tokens, stop_ids):
    from transformers.cache_utils import DynamicCache
    past = DynamicCache()
    kw = dict(input_ids=inputs["input_ids"], past_key_values=past,
              use_cache=True, return_dict=True,
              attention_mask=inputs.get("attention_mask"))
    for k in ["pixel_values", "image_grid_thw"]:
        if inputs.get(k) is not None:
            kw[k] = inputs[k]
    prefill_len = inputs["input_ids"].shape[1]
    out = target_vlm(**kw)
    tok = out.logits[:, -1:, :].argmax(dim=-1)
    gen = tok
    if tok.item() in stop_ids:
        return gen
    for step in range(max_new_tokens - 1):
        cp = torch.tensor([prefill_len + step + 1], device=gen.device)
        out = target_vlm(input_ids=tok, past_key_values=past, cache_position=cp,
                         use_cache=True, return_dict=True)
        tok = out.logits[:, -1:, :].argmax(dim=-1)
        gen = torch.cat([gen, tok], dim=1)
        if tok.item() in stop_ids:
            break
    return gen

@torch.inference_mode()

class _FirstFwd:
    def __init__(self, module):
        self.m = module; self.t = None
    def __enter__(self):
        def h(mod, i, o):
            if self.t is None:
                torch.cuda.synchronize(); self.t = time.perf_counter()
        self.h = self.m.register_forward_hook(h); return self
    def __exit__(self, *a):
        self.h.remove()

@torch.inference_mode()
def prefill_probe(target_vlm, inputs):
    import time as _t
    from transformers.cache_utils import DynamicCache
    kw = dict(input_ids=inputs["input_ids"], past_key_values=DynamicCache(),
              use_cache=True, return_dict=True,
              attention_mask=inputs.get("attention_mask"))
    for k in ["pixel_values", "image_grid_thw"]:
        if inputs.get(k) is not None:
            kw[k] = inputs[k]
    torch.cuda.synchronize(); s = _t.perf_counter()
    target_vlm(**kw)
    torch.cuda.synchronize()
    return _t.perf_counter() - s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_path", required=True)
    ap.add_argument("--clips_dir", required=True)
    ap.add_argument("--num_clips", type=int, default=40)
    ap.add_argument("--uuids_file", type=str, default=None)
    ap.add_argument("--offset", type=int, default=20000)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--num_target_features", type=int, default=5)
    ap.add_argument("--mask_token_id", type=int, default=151662)
    ap.add_argument("--output_json", required=True)
    ap.add_argument("--prune", default="none", help="none|random_<r>|stride_<r>: prune the DRAFT context vision rows at inference (1d/3d drafts only)")
    ap.add_argument("--prune_seed", type=int, default=0)
    ap.add_argument("--draft", action="append", required=True,
                    help="name:path:layers:block:rope (rope=1d|3d|fd|ctx; fd = FlashDrive HF draft dir, "
                         "sliding context_len window, stateless draft; ctx = OUR ckpt trained with "
                         "--context_len/--target_layer_ids (FlashDrive recipe), evaluated with the "
                         "same ctxwin protocol using the ckpt's metadata)")
    args = ap.parse_args()

    device = torch.device("cuda")
    print(f"Loading target: {args.target_path}")
    model = Alpamayo1_5.from_pretrained(
        args.target_path, dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    target = model.vlm.to(device).eval()
    print(f"  [mem] target dtype={next(target.parameters()).dtype} allocated={torch.cuda.memory_allocated()/2**30:.1f} GiB "
          f"total={torch.cuda.get_device_properties(0).total_memory/2**30:.0f} GiB", flush=True)
    try:
        _vc = getattr(getattr(target, "visual", None), "config", None)
        print(f"  [attn] text={target.config.get_text_config()._attn_implementation} "
              f"vision={getattr(_vc, '_attn_implementation', None)} top={target.config._attn_implementation}", flush=True)
    except Exception as _e:
        print("  [attn] ?", _e, flush=True)
    n_layers = target.config.get_text_config().num_hidden_layers
    tlids = build_target_layer_ids(n_layers, args.num_target_features)
    print(f"  target layers={n_layers} tlids={tlids}")

    clips = sorted(glob.glob(os.path.join(args.clips_dir, "*.pt")))
    if args.uuids_file:
        import json as _json
        from pathlib import Path as _P
        _w=set(_json.load(open(args.uuids_file)))
        clips=[p for p in clips if _P(p).stem in _w]
    clips = clips[args.offset : args.offset + args.num_clips]
    print(f"Eval clips: {len(clips)} (offset {args.offset})")

    results = {}
    for spec in args.draft:
        name, path, layers, block, rope = spec.split(":")
        layers, block = int(layers), int(block)
        print(f"\n=== {name}: {path} (L={layers} b={block} {rope}) ===")
        try:
            from alpamayo_r1.models.hf_ckpt import resolve_checkpoint
            path = resolve_checkpoint(path)
        except FileNotFoundError as e:
            print(f"  {e}")
        if not os.path.exists(path):
            print("  MISSING ckpt, skipping"); continue
        fd_meta = None
        if rope == "fd":
            draft, fd_meta = build_dflash_draft_from_hf_dir(target, path, device)
            assert fd_meta["block_size"] == block, (fd_meta["block_size"], block)
            spec_fn = functools.partial(
                vlm_spec_generate_ctxwin,
                context_len=fd_meta["context_len"], mask_embedding=fd_meta["mask_embedding"],
            )
            missing, unexpected = fd_meta["missing"], fd_meta["unexpected"]
            print(f"  FlashDrive draft: context_len={fd_meta['context_len']} "
                  f"target_layer_ids={fd_meta['target_layer_ids']} mask_token_id={fd_meta['mask_token_id']}")
        elif rope == "ctx":
            raw = torch.load(path, map_location="cpu", weights_only=False)
            ck_tl = raw.get("target_layer_ids") or list(tlids)
            ck_ctx = int(raw.get("context_len") or 8)
            mask_id = raw.get("mask_token_id") or args.mask_token_id
            draft = build_dflash_draft_for_qwen3vl(
                target, num_draft_layers=layers, block_size=block,
                mask_token_id=mask_id, target_layer_ids=ck_tl,
            ).to(torch.bfloat16).to(device).eval()
            missing, unexpected = draft.load_state_dict(raw["state_dict"], strict=False)
            me = raw.get("mask_embedding")
            if me is not None:
                me = me.reshape(-1).to(torch.bfloat16).to(device)
            spec_fn = functools.partial(vlm_spec_generate_ctxwin, context_len=ck_ctx, mask_embedding=me)
            fd_meta = {"context_len": ck_ctx, "target_layer_ids": list(ck_tl), "mask_token_id": mask_id}
            print(f"  ctx-recipe draft: context_len={ck_ctx} target_layer_ids={ck_tl} mask_token_id={mask_id}")
            del raw
        else:
          ckpt = load_draft_checkpoint(path, map_location=device)
          mask_id = ckpt["mask_token_id"] or args.mask_token_id
          if rope == "3d":
            draft = build_dflash_draft_mrope3d_for_qwen3vl(
                target, num_draft_layers=layers, block_size=block,
                mask_token_id=mask_id, target_layer_ids=tlids,
            ).to(torch.bfloat16).to(device).eval()
            spec_fn = vlm_spec_generate_3d
          else:
            draft = build_dflash_draft_for_qwen3vl(
                target, num_draft_layers=layers, block_size=block,
                mask_token_id=mask_id, target_layer_ids=tlids,
            ).to(torch.bfloat16).to(device).eval()
            spec_fn = vlm_spec_generate
          missing, unexpected = draft.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"  load: missing={len(missing)} unexpected={len(unexpected)}")

        ar_tok = ar_t = sp_tok = sp_t = 0
        pf_t = 0.0
        ar_pf_t = 0.0; sp_pf_t = 0.0
        accepts, n_ok = [], 0
        warmed = False
        kept_frac = []
        if args.prune != "none" and rope not in ("1d", "3d"):
            raise SystemExit(f"--prune only supported for 1d/3d drafts (got rope={rope})")
        for i, cf in enumerate(clips):
            try:
                inputs = build_inputs(cf, device)
            except Exception as e:
                print(f"  [{i}] skip {Path(cf).stem}: {e}"); continue
            pk = make_prune_keep(inputs["input_ids"], args.prune, _random.Random(args.prune_seed * 100003 + i), device)
            pkw = {}
            if pk is not None:
                pkw = {"prune_keep": pk}
                nv = int((inputs["input_ids"].view(-1) == VISION_PAD).sum())
                kept_frac.append((int(pk.numel()) - (inputs["input_ids"].shape[1] - nv)) / max(nv, 1))
            if not warmed:
                _ = ar_generate(target, inputs, 4, DEFAULT_STOP_TOKENS)
                _ = spec_fn(target, draft, inputs["input_ids"],
                            pixel_values=inputs.get("pixel_values"),
                            image_grid_thw=inputs.get("image_grid_thw"),
                            attention_mask=inputs.get("attention_mask"),
                            max_new_tokens=4, block_size=block,
                            stop_token_ids=DEFAULT_STOP_TOKENS, **pkw)
                torch.cuda.synchronize(); warmed = True
            _mt = os.environ.get("MEM_TRACE")
            if _mt: torch.cuda.reset_peak_memory_stats(); print(f"  [memtrace] before AR alloc={torch.cuda.memory_allocated()/2**30:.1f}", flush=True)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with _FirstFwd(target) as _fa:
                ar = ar_generate(target, inputs, args.max_new_tokens, DEFAULT_STOP_TOKENS)
            torch.cuda.synchronize(); t1 = time.perf_counter()
            if _mt: print(f"  [memtrace] after AR peak={torch.cuda.max_memory_allocated()/2**30:.1f} alloc={torch.cuda.memory_allocated()/2**30:.1f}", flush=True); torch.cuda.reset_peak_memory_stats()
            with _FirstFwd(target) as _fs:
              sp = spec_fn(target, draft, inputs["input_ids"],
                         pixel_values=inputs.get("pixel_values"),
                         image_grid_thw=inputs.get("image_grid_thw"),
                         attention_mask=inputs.get("attention_mask"),
                         max_new_tokens=args.max_new_tokens, block_size=block,
                         stop_token_ids=DEFAULT_STOP_TOKENS, **pkw)
            torch.cuda.synchronize(); t2 = time.perf_counter()
            if _mt: print(f"  [memtrace] after spec peak={torch.cuda.max_memory_allocated()/2**30:.1f} alloc={torch.cuda.memory_allocated()/2**30:.1f}", flush=True); torch.cuda.reset_peak_memory_stats()
            ar_pf_t += (_fa.t - t0) if _fa.t else 0.0
            sp_pf_t += (_fs.t - t1) if _fs.t else 0.0
            pf = prefill_probe(target, inputs)
            pf_t += pf
            if _mt: print(f"  [memtrace] after probe peak={torch.cuda.max_memory_allocated()/2**30:.1f} alloc={torch.cuda.memory_allocated()/2**30:.1f} "
                          f"input_ids={tuple(inputs['input_ids'].shape)} pixel_values={tuple(inputs['pixel_values'].shape) if inputs.get('pixel_values') is not None else None} "
                          f"grid={inputs['image_grid_thw'].shape if inputs.get('image_grid_thw') is not None else None}", flush=True)
            ar_tok += ar.shape[1]; ar_t += t1 - t0
            sp_tok += sp["num_output_tokens"]; sp_t += t2 - t1
            accepts.extend(sp["acceptance_lengths"]); n_ok += 1
            _al = sp["acceptance_lengths"]
            print(f"  CLIP {i} {Path(cf).stem} acc={sum(_al)/max(len(_al),1):.3f} n_iter={len(_al)} ar_tok={ar.shape[1]} sp_tok={sp['num_output_tokens']} "
                  f"ar_s={t1-t0:.3f} sp_s={t2-t1:.3f} peak_mem={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)

        avg_acc = sum(accepts) / max(1, len(accepts))
        speedup = (sp_tok / sp_t) / (ar_tok / ar_t) if sp_t and ar_t else 0
        kv = (sum(kept_frac) / len(kept_frac)) if kept_frac else 1.0
        print(f"  RESULT {name}: clips={n_ok} accept={avg_acc:.3f}/{block} "
              f"ar_tps={ar_tok/ar_t:.1f} sp_tps={sp_tok/sp_t:.1f} speedup={speedup:.3f}x prune={args.prune} kept_vis={kv:.3f}")
        results[name] = {
            "ckpt": path, "layers": layers, "block": block, "rope": rope,
            "clips": n_ok, "avg_accept": avg_acc,
            "ar_tps": ar_tok / ar_t, "sp_tps": sp_tok / sp_t,
            "speedup": speedup, "load_missing": len(missing),
            "context_len": (fd_meta["context_len"] if fd_meta else None),
            "target_layer_ids": (fd_meta["target_layer_ids"] if fd_meta else list(tlids)),
            "prefill_s_total": pf_t,
            "prune": args.prune, "kept_vision_frac": kv,
            "reasoning_speedup": ((sp_tok / max(sp_t - sp_pf_t, 1e-9)) / (ar_tok / max(ar_t - ar_pf_t, 1e-9))) if sp_t and ar_t else 0,
            "reasoning_speedup_probe": ((sp_tok / max(sp_t - pf_t, 1e-9)) / (ar_tok / max(ar_t - pf_t, 1e-9))) if sp_t and ar_t else 0,
            "ar_prefill_hook_s_total": ar_pf_t, "sp_prefill_hook_s_total": sp_pf_t,
            "ar_tok": ar_tok, "ar_t": ar_t, "sp_tok": sp_tok, "sp_t": sp_t,
        }
        del draft
        torch.cuda.empty_cache()

    with open(args.output_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nEVAL_DONE {args.output_json}")

if __name__ == "__main__":
    main()
