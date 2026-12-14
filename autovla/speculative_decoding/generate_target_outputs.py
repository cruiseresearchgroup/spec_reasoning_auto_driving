from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speculative_decoding.autovla_compat import safe_load_pdms_state_dict

from models.autovla import SFTAutoVLA
from dataset_utils.sft_dataset import SFTDataset
from transformers import AutoProcessor

@torch.no_grad()
def generate_tokens(model, inputs, max_new_tokens=512, temperature=0.0):
    input_ids = inputs["input_ids"]
    prompt_len = input_ids.shape[1]

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=(temperature > 0),
        temperature=temperature if temperature > 0 else None,
        use_cache=True,
    )
    for key in ["pixel_values_videos", "video_grid_thw", "attention_mask"]:
        if inputs.get(key) is not None:
            gen_kwargs[key] = inputs[key]

    eos_ids = [151645, 151643]
    output_ids = model.generate(input_ids, eos_token_id=eos_ids, **gen_kwargs)
    generated_ids = output_ids[0, prompt_len:]
    num_generated = len(generated_ids)

    if num_generated == 0:
        return None

    return {
        "output_token_ids": generated_ids.cpu(),
        "num_generated": num_generated,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_split", type=str, default="val",
                        help="Which data split to use: 'train' or 'val'")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_scenes", type=int, default=1000)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--force_complex_opener_frac", type=float, default=0.0,
                        help="Off-shelf sets without GT CoT (cot_output=[]) would all get the straight "
                             "opener. Seed the COMPLEX opener for this fraction of scenes (deterministic: "
                             "idx %% 100 < frac*100) so the output regime matches the on-pool held-out mix.")
    args = parser.parse_args()

    device = "cuda"
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.config) as f:
        config = yaml.safe_load(f)

    print(f"Loading model from {args.checkpoint}...")
    model = SFTAutoVLA(config)
    safe_load_pdms_state_dict(model, args.checkpoint)
    model.to(device)
    model.eval()

    vlm = model.autovla.vlm
    processor = model.autovla.processor

    data_config = config["data"][args.data_split]
    dataset = SFTDataset(data_config, config["model"], processor)

    indices = list(range(min(len(dataset), args.max_scenes)))
    if args.num_shards > 1:
        part_len = len(indices) // args.num_shards
        start = args.shard * part_len
        end = start + part_len if args.shard < args.num_shards - 1 else len(indices)
        indices = indices[start:end]

    print(f"Processing {len(indices)} scenes (shard {args.shard}/{args.num_shards})")

    generated = 0
    skipped = 0
    t0 = time.time()

    for i, idx in enumerate(indices):
        entry = dataset.scenes[idx]
        token = Path(entry[0]).stem if isinstance(entry[0], str) else f"scene_{idx}"
        out_path = os.path.join(args.output_dir, f"{token}.pt")

        if os.path.exists(out_path):
            skipped += 1
            continue

        try:
            sample = dataset[idx]
            if sample is None:
                continue

            full_text = sample["text"] if "text" in sample else ""
            COMPLEX_OPENER = "<think>\nThis is a complex scenario requiring additional reasoning.\n"
            marker = "<|im_start|>assistant\n"
            marker_pos = full_text.find(marker)
            template_type = "unknown"
            if marker_pos >= 0:
                base_cut = marker_pos + len(marker)
                tail = full_text[base_cut:base_cut + 300]
                if COMPLEX_OPENER in tail:
                    cut = base_cut + tail.index(COMPLEX_OPENER) + len(COMPLEX_OPENER)
                    prompt_text = full_text[:cut]
                    template_type = "complex"
                elif (idx % 100) < int(round(args.force_complex_opener_frac * 100)):
                    prompt_text = full_text[:base_cut] + COMPLEX_OPENER
                    template_type = "complex_forced"
                else:
                    prompt_text = full_text[:base_cut]
                    template_type = "straight"
            else:
                prompt_text = full_text
            inputs = processor(
                text=[prompt_text],
                images=sample.get("image_inputs"),
                videos=sample.get("video_inputs"),
                padding=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            prompt_len = inputs["input_ids"].shape[1]

            result = generate_tokens(
                vlm, inputs,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
            if result is None:
                print(f"  Skip {token}: empty generation")
                continue

            save_data = {
                "token": token,
                "prompt_input_ids": inputs["input_ids"].cpu(),
                "prompt_len": prompt_len,
                "output_token_ids": result["output_token_ids"],
                "num_generated": result["num_generated"],
                "temperature": args.temperature,
                "template_type": template_type,
            }
            for vkey in ["pixel_values_videos", "video_grid_thw"]:
                if inputs.get(vkey) is not None:
                    val = inputs[vkey].cpu()
                    if val.is_floating_point():
                        val = val.to(torch.float16)
                    save_data[vkey] = val

            torch.save(save_data, out_path)
            generated += 1

            if (i + 1) % 10 == 0:
                elapsed = time.time() - t0
                rate = generated / elapsed if elapsed > 0 else 0
                print(f"  [{i+1}/{len(indices)}] generated={generated}, "
                      f"skipped={skipped}, {rate:.2f}/s")

        except Exception as e:
            print(f"  Skip {token}: {type(e).__name__}: {str(e)[:80]}")
            torch.cuda.empty_cache()
            continue

    print(f"Done: {generated} generated, {skipped} skipped")

if __name__ == "__main__":
    main()
