from __future__ import annotations

import argparse
import glob
import json
import random
import os
import sys
import time
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache

SCRIPT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPT_DIR / "src"))

from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
from alpamayo_r1 import helper
from alpamayo_r1.models.dflash_draft import get_qwen3vl_embed_and_head
from alpamayo_r1.models.eagle3_draft import (
    Eagle3DraftModel, Eagle3DraftConfig, build_eagle3_draft_for_qwen3vl,
    load_eagle3_ckpt,
)

DEFAULT_STOP_TOKENS = [155681, 151645, 151643]

def _build_draft_from_ckpt(target, ckpt, dtype=torch.bfloat16):
    sd = ckpt["state_dict"]
    cfg_dict = ckpt.get("config", {})
    target_layer_ids = ckpt.get("target_layer_ids") or [1, 17, 32]
    rollout_length = ckpt.get("rollout_length", 7)

    text_cfg = target.config.get_text_config()
    cfg = Eagle3DraftConfig(
        hidden_size=cfg_dict.get("hidden_size", text_cfg.hidden_size),
        intermediate_size=cfg_dict.get("intermediate_size", text_cfg.intermediate_size),
        num_hidden_layers=1,
        num_attention_heads=cfg_dict.get("num_attention_heads", text_cfg.num_attention_heads),
        num_key_value_heads=cfg_dict.get("num_key_value_heads", text_cfg.num_key_value_heads),
        vocab_size=cfg_dict.get("vocab_size", text_cfg.vocab_size),
        rms_norm_eps=cfg_dict.get("rms_norm_eps", text_cfg.rms_norm_eps),
        rope_theta=cfg_dict.get("rope_theta", getattr(text_cfg, "rope_theta", 10000)),
        max_position_embeddings=cfg_dict.get("max_position_embeddings",
                                              getattr(text_cfg, "max_position_embeddings", 8192)),
        target_layer_ids=target_layer_ids,
        rollout_length=rollout_length,
    )
    model = Eagle3DraftModel(cfg).to(dtype=dtype)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[eagle3-load] target_layer_ids={target_layer_ids} rollout={rollout_length} "
          f"missing={len(missing)} unexpected={len(unexpected)}")
    return model

@torch.inference_mode()
def prefill_probe(target, inputs):
    kw = dict(input_ids=inputs["input_ids"], past_key_values=DynamicCache(),
              use_cache=True, return_dict=True)
    for k in ["pixel_values", "pixel_values_videos", "image_grid_thw",
              "video_grid_thw", "attention_mask"]:
        if inputs.get(k) is not None:
            kw[k] = inputs[k]
    torch.cuda.synchronize(); s = time.perf_counter()
    target(**kw)
    torch.cuda.synchronize()
    return time.perf_counter() - s

@torch.inference_mode()
def ar_baseline_generate(target, embed_tokens, lm_head, inputs, max_new_tokens,
                         stop_token_ids, device):
    past = DynamicCache()
    prefill = target(**inputs, past_key_values=past, use_cache=True, return_dict=True)
    prefill_len = inputs["input_ids"].shape[1]
    next_tok = prefill.logits[:, -1:, :].argmax(dim=-1)
    generated = next_tok
    for step in range(max_new_tokens):
        if next_tok.item() in stop_token_ids:
            break
        cache_pos = torch.tensor([prefill_len + step + 1], device=device)
        out = target(input_ids=next_tok, past_key_values=past,
                     cache_position=cache_pos, use_cache=True, return_dict=True)
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        generated = torch.cat([generated, next_tok], dim=1)
    return generated

def _draft_prefill(draft, embed_tokens, fc_in, shifted_ids, position_ids, device):
    L = shifted_ids.shape[1]
    input_emb = embed_tokens(shifted_ids).to(fc_in.dtype)
    attn_mask = draft._prepare_decoder_attention_mask(
        torch.ones((1, L), dtype=torch.bool, device=device),
        (1, L), input_emb.dtype, device, past_kv_len=0,
    )
    cache_hidden = [[], []]
    h_step0, cache_hidden = draft.midlayer(
        input_emb=input_emb,
        hidden_states=fc_in,
        cache_hidden=cache_hidden,
        attention_mask=attn_mask,
        position_ids=position_ids,
    )
    return h_step0, cache_hidden

def _chain_step(draft, embed_tokens, lm_head, cache_hidden, chain_hidden,
                next_input_token, virtual_pos_id, prefix_len, device):
    input_emb = embed_tokens(next_input_token).to(chain_hidden.dtype)
    attn_mask = torch.zeros((1, 1, 1, prefix_len), dtype=chain_hidden.dtype, device=device)
    h_step, cache_hidden = draft.midlayer(
        input_emb=input_emb,
        hidden_states=chain_hidden,
        cache_hidden=cache_hidden,
        attention_mask=attn_mask,
        position_ids=virtual_pos_id,
    )
    proposal = lm_head(draft.norm(h_step)).argmax(-1)
    return proposal, h_step, cache_hidden

VISION_PAD = 151655
_PRUNE = {"keep": None}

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

@torch.inference_mode()
def eagle3_spec_generate(target, draft, embed_tokens, lm_head, inputs,
                         gamma, max_new_tokens, stop_token_ids, device):
    target_layer_ids = list(draft.target_layer_ids)
    n_ctx = len(target_layer_ids)

    target_past = DynamicCache()
    pkw = dict(input_ids=inputs["input_ids"],
               attention_mask=inputs["attention_mask"],
               past_key_values=target_past, use_cache=True,
               output_hidden_states=True, return_dict=True)
    if "pixel_values" in inputs:
        pkw["pixel_values"] = inputs["pixel_values"]
    if "image_grid_thw" in inputs:
        pkw["image_grid_thw"] = inputs["image_grid_thw"]
    prefill_t = target(**pkw)
    target_h_prompt = [prefill_t.hidden_states[idx + 1] for idx in target_layer_ids]
    prefill_len = target_h_prompt[0].shape[1]
    bonus = prefill_t.logits[:, -1:, :].argmax(dim=-1)
    del prefill_t

    committed_text = bonus.clone()
    target_h_committed = list(target_h_prompt)

    acceptance_lengths = []
    iters = 0
    output_tokens = bonus.clone()

    while output_tokens.shape[1] < max_new_tokens:
        iters += 1

        canon_len = target_h_committed[0].shape[1]
        prompt_ids = inputs["input_ids"][:, :canon_len]
        full_committed = torch.cat([prompt_ids, output_tokens[:, :-1]], dim=1) \
            if output_tokens.shape[1] > 1 else prompt_ids
        last_bonus = output_tokens[:, -1:]
        shifted_ids = torch.cat([full_committed[:, 1:], last_bonus], dim=1)
        L = shifted_ids.shape[1]

        if _PRUNE["keep"] is not None:
            idx = torch.cat([_PRUNE["keep"], torch.arange(prefill_len, L, device=device, dtype=torch.long)])
            fc_input = draft.fc(torch.cat([h[:, idx, :] for h in target_h_committed], dim=-1))
            shifted_sel = shifted_ids[:, idx]
            pos_ids = idx.unsqueeze(0)
            Lp = idx.numel()
        else:
            fc_input = draft.fc(torch.cat([h[:, :L, :] for h in target_h_committed], dim=-1))
            pos_ids = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0)
            shifted_sel = shifted_ids
            Lp = L

        h_step0_full, cache_hidden = _draft_prefill(
            draft, embed_tokens, fc_input, shifted_sel, pos_ids, device,
        )
        last_h = h_step0_full[:, -1:, :]
        proposal_0 = lm_head(draft.norm(last_h)).argmax(-1)
        proposals = [proposal_0]
        chain_hidden = last_h
        next_input = proposal_0

        virtual_pos = torch.tensor([[L - 1]], device=device, dtype=torch.long)
        for step in range(1, gamma):
            proposal_k, chain_hidden, cache_hidden = _chain_step(
                draft, embed_tokens, lm_head, cache_hidden, chain_hidden,
                next_input, virtual_pos, prefix_len=Lp, device=device,
            )
            proposals.append(proposal_k)
            next_input = proposal_k
        proposal_ids = torch.cat(proposals, dim=1)

        verify_in = torch.cat([last_bonus, proposal_ids], dim=1)
        bonus_abs_pos = prefill_len + output_tokens.shape[1] - 1
        cpos = torch.arange(bonus_abs_pos, bonus_abs_pos + gamma + 1, device=device)
        t_out = target(input_ids=verify_in, past_key_values=target_past,
                       cache_position=cpos, use_cache=True,
                       output_hidden_states=True, return_dict=True)
        target_argmax = t_out.logits.argmax(dim=-1)
        target_h_verify = [t_out.hidden_states[idx + 1] for idx in target_layer_ids]
        del t_out

        n_acc = 0
        for k in range(gamma):
            if proposal_ids[0, k].item() == target_argmax[0, k].item():
                n_acc += 1
            else:
                break
        if n_acc < gamma:
            new_bonus = target_argmax[:, n_acc:n_acc + 1]
        else:
            new_bonus = target_argmax[:, -1:]
        accepted = proposal_ids[:, :n_acc]
        committed_new = torch.cat([accepted, new_bonus], dim=1)
        output_tokens = torch.cat([output_tokens, committed_new], dim=1)

        acceptance_lengths.append(n_acc + 1)

        new_committed_total = prefill_len + output_tokens.shape[1]
        target_past.crop(new_committed_total - 1)

        for li in range(n_ctx):
            new_h = target_h_verify[li][:, : n_acc + 1, :]
            target_h_committed[li] = torch.cat([target_h_committed[li], new_h], dim=1)

        if any(t.item() in stop_token_ids for t in committed_new[0]):
            break

    return {
        "output_ids": output_tokens,
        "num_output_tokens": output_tokens.shape[1],
        "acceptance_lengths": acceptance_lengths,
    }

def build_inputs(clip_path, processor, device):
    clip = torch.load(clip_path, weights_only=False)
    if "prompt_input_ids" in clip:
        out = {"input_ids": clip["prompt_input_ids"].to(device)}
        out["attention_mask"] = torch.ones_like(out["input_ids"], device=device)
        if "pixel_values" in clip:
            out["pixel_values"] = clip["pixel_values"].to(torch.bfloat16).to(device)
        if "image_grid_thw" in clip:
            out["image_grid_thw"] = clip["image_grid_thw"].to(device)
        return out
    if "messages" not in clip:
        frames = clip["data"]["image_frames"].flatten(0, 1)
        messages = helper.create_message(frames)
    else:
        messages = clip["messages"]
    prompt_messages = [m for m in messages if m["role"] != "assistant"]
    inputs = processor.apply_chat_template(
        prompt_messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    )
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_path", required=True)
    ap.add_argument("--draft_path", required=True)
    ap.add_argument("--clips_dir", required=True)
    ap.add_argument("--uuids_file", type=str, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--num_clips", type=int, default=100)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--gamma", type=int, default=7,
                    help="Number of tokens draft proposes per iter. Equal to "
                         "the rollout_length used at training (default 7).")
    ap.add_argument("--stop_token_ids", type=int, nargs="+", default=DEFAULT_STOP_TOKENS)
    ap.add_argument("--output_json", type=str, default=None)
    ap.add_argument("--prune", type=str, default="none",
                    help="2026-11-12: none | random_<r> | stride_<r> — fraction r of the prompt's vision rows the DRAFT keeps")
    ap.add_argument("--prune_seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda"

    print(f"loading target from {args.target_path}")
    model = AlpamayoR1.from_pretrained(args.target_path, dtype=torch.bfloat16)
    target = model.vlm.to(device).eval()
    tokenizer = model.tokenizer
    processor = helper.get_processor(tokenizer)
    embed_tokens, lm_head = get_qwen3vl_embed_and_head(target)

    print(f"loading EAGLE-3 draft from {args.draft_path}")
    ckpt = load_eagle3_ckpt(args.draft_path, map_location=device)
    draft = _build_draft_from_ckpt(target, ckpt).to(device).eval()

    all_clips = sorted(glob.glob(os.path.join(args.clips_dir, "*.pt")))
    if args.uuids_file:
        with open(args.uuids_file) as f:
            wanted = set(json.load(f))
        clips = [p for p in all_clips if Path(p).stem in wanted]
        print(f"Evaluating {len(clips)} clips from {args.uuids_file}")
    else:
        clips = all_clips[args.offset:args.offset + args.num_clips]
        print(f"Evaluating clips [{args.offset}:{args.offset + args.num_clips}] ({len(clips)})")

    per_clip, all_iter_tokens = [], []
    ar_tok_total, ar_time_total = 0, 0.0
    sp_tok_total, sp_time_total = 0, 0.0
    warmed = False
    gamma = args.gamma
    pf_time_total = 0.0
    block_size = gamma + 1

    for i, cf in enumerate(clips):
        try:
            inputs = build_inputs(cf, processor, device)
        except Exception as e:
            print(f"  skip {Path(cf).stem}: build_inputs {type(e).__name__}: {str(e)[:80]}")
            continue
        _PRUNE["keep"] = make_prune_keep(inputs["input_ids"], args.prune, random.Random(args.prune_seed * 100003 + i), device)

        if not warmed:
            _ = ar_baseline_generate(target, embed_tokens, lm_head, inputs,
                                     max_new_tokens=8, stop_token_ids=args.stop_token_ids,
                                     device=device)
            _ = eagle3_spec_generate(target, draft, embed_tokens, lm_head, inputs,
                                      gamma=gamma, max_new_tokens=8,
                                      stop_token_ids=args.stop_token_ids, device=device)
            warmed = True

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ar_out = ar_baseline_generate(target, embed_tokens, lm_head, inputs,
                                       max_new_tokens=args.max_new_tokens,
                                       stop_token_ids=args.stop_token_ids,
                                       device=device)
        torch.cuda.synchronize()
        ar_t = time.perf_counter() - t0
        ar_toks = ar_out.shape[1]

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sp = eagle3_spec_generate(target, draft, embed_tokens, lm_head, inputs,
                                  gamma=gamma, max_new_tokens=args.max_new_tokens,
                                  stop_token_ids=args.stop_token_ids, device=device)
        torch.cuda.synchronize()
        sp_t = time.perf_counter() - t0
        sp_toks = sp["num_output_tokens"]
        iter_tokens = sp.get("acceptance_lengths", [])
        pf_t = prefill_probe(target, inputs); pf_time_total += pf_t

        ar_tok_total += ar_toks; ar_time_total += ar_t
        sp_tok_total += sp_toks; sp_time_total += sp_t
        all_iter_tokens.extend(iter_tokens)

        per_clip.append({
            "clip": Path(cf).stem,
            "ar_tokens": int(ar_toks), "ar_time": ar_t, "ar_tps": ar_toks / max(ar_t, 1e-9),
            "sp_tokens": int(sp_toks), "sp_time": sp_t, "sp_tps": sp_toks / max(sp_t, 1e-9),
            "avg_iter_tokens": (sum(iter_tokens) / len(iter_tokens)) if iter_tokens else 0.0,
            "num_iterations": len(iter_tokens),
            "prefill_time": pf_t,
        })
        if (i + 1) % 20 == 0 or i == len(clips) - 1:
            print(f"  [{i+1}/{len(clips)}] {Path(cf).stem}: "
                  f"AR {ar_toks}t/{ar_t:.2f}s ({ar_toks/max(ar_t,1e-9):.1f} tok/s) | "
                  f"Spec {sp_toks}t/{sp_t:.2f}s ({sp_toks/max(sp_t,1e-9):.1f} tok/s), "
                  f"avg_iter={per_clip[-1]['avg_iter_tokens']:.2f}/{block_size}")

    print("\n" + "=" * 60)
    print("E2E EAGLE-3 SPEC DECODING — SUMMARY")
    print("=" * 60)
    ar_tps = ar_tok_total / max(ar_time_total, 1e-9)
    sp_tps = sp_tok_total / max(sp_time_total, 1e-9)
    avg_iter = sum(all_iter_tokens) / max(len(all_iter_tokens), 1)
    speedup = sp_tps / max(ar_tps, 1e-9)
    reasoning_speedup = ((sp_tok_total / max(sp_time_total - pf_time_total, 1e-9)) /
                         (ar_tok_total / max(ar_time_total - pf_time_total, 1e-9))) if ar_tok_total else 0.0
    print(f"  Prefill total:     {pf_time_total:.2f}s  |  Reasoning-only speedup: {reasoning_speedup:.3f}x")
    print(f"  Clips evaluated:  {len(per_clip)}")
    print(f"  AR baseline:       {ar_tok_total} tok / {ar_time_total:.2f}s = {ar_tps:.2f} tok/s")
    print(f"  Spec decoding:     {sp_tok_total} tok / {sp_time_total:.2f}s = {sp_tps:.2f} tok/s")
    print(f"  Speedup:           {speedup:.3f}x")
    print(f"  Avg tokens/iter:   {avg_iter:.2f} / {block_size}  (n_iter={len(all_iter_tokens)})")

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump({
                "target_path": args.target_path,
                "draft_path": args.draft_path,
                "clips_dir": args.clips_dir,
                "num_clips_evaluated": len(per_clip),
                "gamma": gamma,
                "prune": args.prune,
                "block_size": block_size,
                "ar_tokens_per_sec": ar_tps,
                "sp_tokens_per_sec": sp_tps,
                "speedup": speedup,
                "prefill_s_total": pf_time_total,
                "reasoning_speedup": reasoning_speedup,
                "avg_iter_tokens": avg_iter,
                "num_iterations": len(all_iter_tokens),
                "per_clip": per_clip,
            }, f, indent=2)
        print(f"JSON written to {args.output_json}")

if __name__ == "__main__":
    main()
