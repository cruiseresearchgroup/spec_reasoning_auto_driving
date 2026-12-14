import argparse, json, os, sys
from pathlib import Path
import torch

sys.argv_backup = list(sys.argv)
ap = argparse.ArgumentParser()
ap.add_argument("--code_root", required=True); ap.add_argument("--base_model", required=True); ap.add_argument("--ckpt", required=True)
ap.add_argument("--ref_pt", required=True); ap.add_argument("--pack_dir", required=True); ap.add_argument("--k", type=int, default=0)
ap.add_argument("--attn", default="sdpa"); ap.add_argument("--max_new_tokens", type=int, default=160)
args = ap.parse_args()
sys.path.insert(0, str(Path(args.code_root) / "autovla_src"))
sys.path.insert(0, str(Path(args.code_root)))
import run_demo_autovla as R
from qwen_vl_utils import process_vision_info
from speculative_decoding.eval_e2e_speedup import autoregressive_generate

args.codebook = f"{args.code_root}/autovla_src/codebook_cache/agent_vocab.pkl"
dev = torch.device("cuda")
vlm, processor, atok = R.load_target(args, dev)
tok = processor.tokenizer
print("[attn]", vlm.config.get_text_config()._attn_implementation, "| transformers", __import__("transformers").__version__)

d = torch.load(args.ref_pt, map_location="cpu", weights_only=False)
ids = d["prompt_input_ids"]; ids = ids if ids.dim() == 2 else ids.unsqueeze(0)
vk = {}
for k in ("pixel_values_videos", "video_grid_thw"):
    if k in d:
        v = d[k]; v = v.to(torch.bfloat16) if v.is_floating_point() else v; vk[k] = v.to(dev)
print(f"[ref] prompt_len={ids.shape[1]} template={d.get('template_type')} grid={d.get('video_grid_thw')} pv={tuple(d['pixel_values_videos'].shape) if 'pixel_values_videos' in d else None}")
print("[ref] recorded target text:", tok.decode(d["output_token_ids"][:120]).replace("\n", "\\n")[:400])
out = autoregressive_generate(vlm, ids.to(dev), vk, max_new_tokens=args.max_new_tokens)
print("[ref] manual-loop AR  :", tok.decode(out.tolist()).replace("\n", "\\n")[:400])
outc = R.ar_generate_cp(vlm, ids.to(dev), vk, max_new_tokens=args.max_new_tokens)
print("[ref] AR + cache_pos  :", tok.decode(outc.tolist()).replace("\n", "\\n")[:400])
with torch.no_grad():
    g = vlm.generate(input_ids=ids.to(dev), **vk, max_new_tokens=args.max_new_tokens, do_sample=False)
print("[ref] HF generate     :", tok.decode(g[0, ids.shape[1]:].tolist()).replace("\n", "\\n")[:400])
ref_text_ids = [t for t in ids[0].tolist() if t not in (151656, 151652, 151653)]

kd = os.path.abspath(os.path.join(args.pack_dir, "inputs", f"k{args.k:02d}"))
st = json.load(open(os.path.join(kd, "state.json")))
messages = R.build_messages(kd, st)
image_inputs, video_inputs = process_vision_info(messages)
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, add_vision_id=True) + R.COMPLEX_OPENER
inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
my_ids = inputs["input_ids"]
print(f"[demo] prompt_len={my_ids.shape[1]} grid={inputs.get('video_grid_thw').tolist()} pv={tuple(inputs['pixel_values_videos'].shape)} "
      f"pv_dtype={inputs['pixel_values_videos'].dtype} pv_mean={inputs['pixel_values_videos'].float().mean():.4f} std={inputs['pixel_values_videos'].float().std():.4f}")
print(f"[ref ] pv_mean={d['pixel_values_videos'].float().mean():.4f} std={d['pixel_values_videos'].float().std():.4f}")
print("[demo] video frames shapes:", [tuple(v.shape) if torch.is_tensor(v) else (len(v), getattr(v[0], 'size', None)) for v in video_inputs])
my_text_ids = [t for t in my_ids[0].tolist() if t not in (151656, 151652, 151653)]
print("[cmp] text-token count ref", len(ref_text_ids), "demo", len(my_text_ids))
print("[ref ] prompt text :", tok.decode(ids[0].tolist()).replace("\n", "\\n")[-900:])
print("[demo] prompt text :", tok.decode(my_ids[0].tolist()).replace("\n", "\\n")[-900:])
vk2 = {}
for k in ("pixel_values_videos", "video_grid_thw"):
    v = inputs[k]; v = v.to(torch.bfloat16) if v.is_floating_point() else v; vk2[k] = v.to(dev)
out2 = autoregressive_generate(vlm, my_ids.to(dev), vk2, max_new_tokens=args.max_new_tokens)
print("[demo] manual-loop AR :", tok.decode(out2.tolist()).replace("\n", "\\n")[:400])
out2c = R.ar_generate_cp(vlm, my_ids.to(dev), vk2, max_new_tokens=args.max_new_tokens)
print("[demo] AR + cache_pos :", tok.decode(out2c.tolist()).replace("\n", "\\n")[:400])
with torch.no_grad():
    g2 = vlm.generate(input_ids=my_ids.to(dev), **vk2, max_new_tokens=args.max_new_tokens, do_sample=False)
print("[demo] HF generate    :", tok.decode(g2[0, my_ids.shape[1]:].tolist()).replace("\n", "\\n")[:400])
text0 = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, add_vision_id=True)
inputs0 = processor(text=[text0], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
with torch.no_grad():
    g3 = vlm.generate(input_ids=inputs0["input_ids"].to(dev), **vk2, max_new_tokens=args.max_new_tokens, do_sample=False)
print("[demo-noseed] HF generate:", tok.decode(g3[0, inputs0["input_ids"].shape[1]:].tolist()).replace("\n", "\\n")[:400])
print("DIAG_DONE")
