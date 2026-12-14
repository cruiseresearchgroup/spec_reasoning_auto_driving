from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import torch
import yaml
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speculative_decoding.autovla_compat import safe_load_pdms_state_dict

from speculative_decoding.dflash_qwen25vl import (
    build_dflash_draft,
    extract_context_feature,
    get_embed_and_head,
    load_draft_checkpoint,
)

def sample(logits: torch.Tensor, temperature: float = 0.0) -> torch.Tensor:
    if temperature < 1e-5:
        return torch.argmax(logits, dim=-1)
    bsz, seq_len, vocab_size = logits.shape
    logits = logits.view(-1, vocab_size) / temperature
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).view(bsz, seq_len)

@torch.no_grad()
def autoregressive_generate(vlm, input_ids, visual_kwargs, max_new_tokens=512):
    device = input_ids.device
    eos_id = 151645

    prefill_kwargs = dict(
        input_ids=input_ids,
        use_cache=True,
        return_dict=True,
    )
    prefill_kwargs.update(visual_kwargs)

    output = vlm(**prefill_kwargs)
    past_key_values = output.past_key_values
    next_token = output.logits[:, -1:, :].argmax(dim=-1)

    generated = [next_token.squeeze()]

    for _ in range(max_new_tokens - 1):
        output = vlm(
            input_ids=next_token,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
        )
        past_key_values = output.past_key_values
        next_token = output.logits[:, -1:, :].argmax(dim=-1)
        generated.append(next_token.squeeze())
        if next_token.item() == eos_id:
            break

    return torch.stack(generated)

@torch.no_grad()
def vlm_spec_generate(
    target, draft, input_ids, visual_kwargs,
    block_size, mask_token_id, max_new_tokens=512,
    stop_token_ids=None, temperature=0.0,
):
    device = input_ids.device

    embed_tokens, lm_head = get_embed_and_head(target)
    draft_target_layer_ids = draft.target_layer_ids if hasattr(draft, 'target_layer_ids') else draft.module.target_layer_ids
    draft_module = draft.module if hasattr(draft, 'module') else draft

    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens

    output_ids = torch.full(
        (1, max_length + block_size), mask_token_id, dtype=torch.long, device=device,
    )
    output_ids[:, :num_input_tokens] = input_ids

    past_key_values_target = DynamicCache()
    past_key_values_draft = DynamicCache()

    prefill_kwargs = dict(
        input_ids=input_ids,
        past_key_values=past_key_values_target,
        use_cache=True,
        output_hidden_states=True,
        return_dict=True,
    )
    prefill_kwargs.update(visual_kwargs)

    output = target(**prefill_kwargs)

    first_token = sample(output.logits[:, -1:, :], temperature)
    output_ids[:, num_input_tokens:num_input_tokens + 1] = first_token

    target_hidden = extract_context_feature(
        output.hidden_states, draft_target_layer_ids
    )

    draft_position_ids = torch.arange(
        max_length + block_size, device=device, dtype=torch.long
    ).unsqueeze(0)

    acceptance_lengths = []
    start = num_input_tokens

    while start < max_length:
        block_output_ids = output_ids[:, start:start + block_size].clone()
        noise_embedding = embed_tokens(block_output_ids)

        draft_hidden = draft_module(
            target_hidden=target_hidden,
            noise_embedding=noise_embedding,
            position_ids=draft_position_ids[
                :, past_key_values_draft.get_seq_length():start + block_size
            ],
            past_key_values=past_key_values_draft,
            use_cache=True,
        )
        draft_logits = lm_head(draft_hidden[:, -block_size + 1:, :])
        past_key_values_draft.crop(start)

        block_output_ids[:, 1:] = sample(draft_logits, temperature=0.0)

        target_cache_len = past_key_values_target.get_seq_length()
        cache_pos = torch.arange(
            target_cache_len, target_cache_len + block_size,
            device=device, dtype=torch.long,
        )
        rope_deltas = getattr(target.model, "rope_deltas", None)
        if rope_deltas is None:
            delta = torch.tensor([0], device=device)
        else:
            delta = rope_deltas.to(device).view(-1)
        base_pos = torch.arange(block_size, device=device, dtype=torch.long) + cache_pos[0]
        vision_positions = base_pos.view(1, 1, -1).expand(3, 1, -1) + delta.view(-1, 1, 1)
        text_positions = base_pos.view(1, 1, -1)
        import transformers
        if int(transformers.__version__.split('.')[1]) >= 57:
            pos_ids_verify = torch.cat([text_positions, vision_positions], dim=0)
        else:
            pos_ids_verify = vision_positions

        min_val = torch.finfo(torch.bfloat16).min
        attn_mask_4d = torch.zeros(
            1, 1, block_size, target_cache_len + block_size,
            device=device, dtype=torch.bfloat16,
        )
        for i in range(block_size):
            attn_mask_4d[0, 0, i, target_cache_len + i + 1:] = min_val

        verify_out = target(
            input_ids=block_output_ids,
            past_key_values=past_key_values_target,
            cache_position=cache_pos,
            position_ids=pos_ids_verify,
            attention_mask=attn_mask_4d,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )

        posterior = sample(verify_out.logits, temperature)
        acceptance_length = (
            (block_output_ids[:, 1:] == posterior[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item()
        )
        output_ids[:, start:start + acceptance_length + 1] = block_output_ids[
            :, :acceptance_length + 1
        ]
        output_ids[:, start + acceptance_length + 1] = posterior[:, acceptance_length]
        start += acceptance_length + 1

        past_key_values_target.crop(target_cache_len + acceptance_length + 1)

        target_hidden = extract_context_feature(
            verify_out.hidden_states, draft_target_layer_ids
        )[:, :acceptance_length + 1, :]

        acceptance_lengths.append(acceptance_length + 1)

        if stop_token_ids and any(
            sid in output_ids[0, num_input_tokens:start].tolist()
            for sid in stop_token_ids
        ):
            break

    output_ids = output_ids[:, :max_length]
    output_ids = output_ids[:, output_ids[0] != mask_token_id]
    if stop_token_ids:
        stop_t = torch.tensor(stop_token_ids, device=output_ids.device)
        idxs = torch.isin(output_ids[0, num_input_tokens:], stop_t).nonzero(as_tuple=True)[0]
        if idxs.numel() > 0:
            output_ids = output_ids[:, :num_input_tokens + idxs[0].item() + 1]

    return {
        "output_ids": output_ids,
        "num_input_tokens": num_input_tokens,
        "num_output_tokens": output_ids.shape[1] - num_input_tokens,
        "acceptance_lengths": acceptance_lengths,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_path", type=str, required=True)
    parser.add_argument("--target_config", type=str, required=True)
    parser.add_argument("--draft_path", type=str, required=True)
    parser.add_argument("--target_outputs_dir", type=str, required=True)
    parser.add_argument("--num_draft_layers", type=int, default=3)
    parser.add_argument("--block_size", type=int, default=16)
    parser.add_argument("--mask_token_id", type=int, default=151662,
                        help="Mask token for draft (151662=fim_pad, NOT 151643=endoftext)")
    parser.add_argument("--num_clips", type=int, default=30)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--eval_offset", type=int, default=22000)
    args = parser.parse_args()

    device = "cuda"

    print(f"Loading target from {args.target_path}...")
    with open(args.target_config) as f:
        config = yaml.safe_load(f)

    from models.autovla import SFTAutoVLA
    target_model = SFTAutoVLA(config)
    safe_load_pdms_state_dict(target_model, args.target_path)
    vlm = target_model.autovla.vlm.to(device).eval()
    embed_tokens, lm_head = get_embed_and_head(vlm)

    print(f"Building draft (layers={args.num_draft_layers}, bs={args.block_size})...")
    draft = build_dflash_draft(
        vlm,
        num_draft_layers=args.num_draft_layers,
        block_size=args.block_size,
        mask_token_id=args.mask_token_id,
        warm_start=False,
    )
    draft = draft.to(torch.bfloat16).to(device)
    load_draft_checkpoint(draft, args.draft_path, device)
    draft.eval()

    for p in vlm.parameters():
        p.requires_grad = False
    for p in draft.parameters():
        p.requires_grad = False

    all_files = sorted(glob.glob(os.path.join(args.target_outputs_dir, "*.pt")))
    val_files = all_files[args.eval_offset:args.eval_offset + args.num_clips]
    print(f"Evaluating {len(val_files)} clips\n")

    print("Warmup...")
    warmup_data = torch.load(val_files[0], weights_only=False)
    warmup_ids = warmup_data["prompt_input_ids"].squeeze(0)[:100].unsqueeze(0).to(device)
    _ = vlm(input_ids=warmup_ids, use_cache=False, return_dict=True)
    torch.cuda.synchronize()
    print("Warmup done\n")

    ar_times = []
    spec_times = []
    ar_tokens_list = []
    spec_tokens_list = []
    all_acceptance = []
    match_count = 0

    eos_id = 151645

    for fi, fpath in enumerate(val_files):
        try:
            data = torch.load(fpath, weights_only=False)
        except Exception:
            continue

        prompt_ids = data["prompt_input_ids"].squeeze(0).to(device)
        input_ids = prompt_ids.unsqueeze(0)

        visual_kwargs = {}
        for vkey in ["pixel_values_videos", "video_grid_thw"]:
            if vkey in data:
                val = data[vkey]
                if val.is_floating_point():
                    val = val.to(torch.bfloat16)
                visual_kwargs[vkey] = val.to(device)

        torch.cuda.synchronize()
        t0 = time.time()
        ar_output = autoregressive_generate(
            vlm, input_ids, visual_kwargs, max_new_tokens=args.max_new_tokens
        )
        torch.cuda.synchronize()
        ar_time = time.time() - t0
        ar_times.append(ar_time)
        ar_tokens_list.append(len(ar_output))

        torch.cuda.empty_cache()

        torch.cuda.synchronize()
        t0 = time.time()
        spec_result = vlm_spec_generate(
            vlm, draft, input_ids, visual_kwargs,
            args.block_size, args.mask_token_id,
            max_new_tokens=args.max_new_tokens,
            stop_token_ids=[eos_id],
        )
        torch.cuda.synchronize()
        spec_time = time.time() - t0
        spec_times.append(spec_time)

        spec_output = spec_result["output_ids"][0, spec_result["num_input_tokens"]:]
        spec_tokens_list.append(len(spec_output))
        all_acceptance.extend(spec_result["acceptance_lengths"])

        min_len = min(len(ar_output), len(spec_output))
        if min_len > 0 and torch.equal(ar_output[:min_len], spec_output[:min_len]):
            match_count += 1

        torch.cuda.empty_cache()

        avg_accept = sum(spec_result["acceptance_lengths"]) / max(len(spec_result["acceptance_lengths"]), 1)

        if (fi + 1) % 5 == 0 or fi == 0:
            avg_ar = sum(ar_times) / len(ar_times)
            avg_spec = sum(spec_times) / len(spec_times)
            avg_speedup = avg_ar / avg_spec if avg_spec > 0 else 0
            print(f"  [{fi+1}/{len(val_files)}] AR={ar_time:.2f}s Spec={spec_time:.2f}s "
                  f"speedup={avg_speedup:.2f}x avg_accept={avg_accept:.1f} "
                  f"match={match_count}/{fi+1}")

    total_ar = sum(ar_times)
    total_spec = sum(spec_times)
    avg_ar = total_ar / len(ar_times)
    avg_spec = total_spec / len(spec_times)
    overall_speedup = total_ar / total_spec if total_spec > 0 else 0
    avg_accept = sum(all_acceptance) / len(all_acceptance) if all_acceptance else 0

    print(f"\n{'='*60}")
    print(f"E2E SPECULATIVE DECODING RESULTS")
    print(f"{'='*60}")
    print(f"  Clips evaluated: {len(ar_times)}")
    print(f"  Block size: {args.block_size}")
    print(f"  Draft layers: {args.num_draft_layers}")
    print(f"")
    print(f"  Autoregressive:")
    print(f"    Avg time: {avg_ar:.2f}s")
    print(f"    Avg tokens: {sum(ar_tokens_list)/len(ar_tokens_list):.0f}")
    print(f"  Speculative:")
    print(f"    Avg time: {avg_spec:.2f}s")
    print(f"    Avg tokens: {sum(spec_tokens_list)/len(spec_tokens_list):.0f}")
    print(f"    Avg acceptance: {avg_accept:.2f} tokens/block")
    print(f"    Total draft iterations: {len(all_acceptance)}")
    print(f"")
    print(f"  WALL-CLOCK SPEEDUP: {overall_speedup:.2f}x")
    print(f"  Output match rate: {match_count}/{len(ar_times)} ({match_count/len(ar_times):.0%})")
    print(f"")
    print(f"  Total AR time: {total_ar:.1f}s")
    print(f"  Total Spec time: {total_spec:.1f}s")

if __name__ == "__main__":
    main()
