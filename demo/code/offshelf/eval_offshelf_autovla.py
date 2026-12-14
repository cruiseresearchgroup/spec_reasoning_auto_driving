import argparse, glob, json, os, sys, time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code_root", required=True)
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--codebook", default=None)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--draft_path", required=True)
    ap.add_argument("--draft_tag", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--num_clips", type=int, default=300)
    ap.add_argument("--num_draft_layers", type=int, default=3)
    ap.add_argument("--block_size", type=int, default=8)
    ap.add_argument("--mask_token_id", type=int, default=151662)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--gpu_tag", default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.code_root) / "autovla_src"))
    if args.codebook is None:
        args.codebook = str(Path(args.code_root) / "autovla_src" / "codebook_cache" / "agent_vocab.pkl")
    import run_demo_autovla as R
    from speculative_decoding.dflash_qwen25vl import build_dflash_draft, load_draft_checkpoint
    from speculative_decoding.eval_e2e_speedup import vlm_spec_generate

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_tag = args.gpu_tag or gpu_name.replace("NVIDIA ", "").replace(" ", "_")
    print(f"gpu={gpu_name} tag={gpu_tag} torch={torch.__version__} draft={args.draft_tag}", flush=True)
    vlm, processor, _ = R.load_target(args, device)
    draft = build_dflash_draft(vlm, num_draft_layers=args.num_draft_layers, block_size=args.block_size,
                               mask_token_id=args.mask_token_id, warm_start=False).to(torch.bfloat16).to(device).eval()
    load_draft_checkpoint(draft, args.draft_path, device)
    for p in draft.parameters():
        p.requires_grad = False

    files = sorted(glob.glob(os.path.join(args.data_dir, "*.pt")))[args.offset:args.offset + args.num_clips]
    print(f"clips: {len(files)} from {args.data_dir}", flush=True)
    res = json.load(open(args.out_json)) if os.path.exists(args.out_json) else {"clips": {}}
    res.update({"gpu": gpu_name, "gpu_tag": gpu_tag, "draft": args.draft_tag, "draft_path": args.draft_path,
                "data_dir": args.data_dir, "block_size": args.block_size, "num_draft_layers": args.num_draft_layers,
                "max_new_tokens": args.max_new_tokens, "torch": torch.__version__})
    sync = R.sync
    warmed = False
    for i, f in enumerate(files):
        cid = Path(f).stem
        if cid in res["clips"]:
            continue
        d = torch.load(f, map_location="cpu", weights_only=False)
        ids = d["prompt_input_ids"]
        ids = (ids if ids.dim() == 2 else ids.unsqueeze(0)).to(device)
        vk = {}
        for k in ("pixel_values_videos", "video_grid_thw", "pixel_values", "image_grid_thw"):
            if k in d and d[k] is not None:
                v = d[k].to(device)
                vk[k] = v.to(torch.bfloat16) if k.startswith("pixel") else v
        if not warmed:
            for _ in range(2):
                R.ar_generate_cp(vlm, ids, vk, max_new_tokens=4)
                vlm_spec_generate(vlm, draft, ids, vk, args.block_size, args.mask_token_id, max_new_tokens=4,
                                  stop_token_ids=[R.EOS])
            sync(); warmed = True
        with R.FirstForwardTimer(vlm) as ft:
            sync(); t0 = time.perf_counter()
            ar_out = R.ar_generate_cp(vlm, ids, vk, max_new_tokens=args.max_new_tokens)
            sync(); ar_total = time.perf_counter() - t0
        ar_prefill = ft.t - t0
        with R.FirstForwardTimer(vlm) as ft:
            sync(); t0 = time.perf_counter()
            sp = vlm_spec_generate(vlm, draft, ids, vk, args.block_size, args.mask_token_id,
                                   max_new_tokens=args.max_new_tokens, stop_token_ids=[R.EOS])
            sync(); sp_total = time.perf_counter() - t0
        sp_prefill = ft.t - t0
        ar_tok = ar_out.tolist()
        sp_tok = sp["output_ids"][0, sp["num_input_tokens"]:].tolist()
        acc = [int(a) for a in sp["acceptance_lengths"]]
        rec = {"prompt_tokens": int(ids.shape[1]), "ar_tokens": len(ar_tok), "sp_tokens": len(sp_tok),
               "ar_prefill_s": ar_prefill, "ar_total_s": ar_total, "sp_prefill_s": sp_prefill, "sp_total_s": sp_total,
               "n_iter": len(acc), "accept_sum": sum(acc), "same_text": ar_tok == sp_tok,
               "ar_text_tail": processor.tokenizer.decode(ar_tok[-24:], skip_special_tokens=False)}
        res["clips"][cid] = rec
        R.atomic_json(res, args.out_json)
        print(f"[{i+1}/{len(files)}] {cid} ar {len(ar_tok)}t {ar_total:.2f}s | sp {len(sp_tok)}t {sp_total:.2f}s "
              f"acc {sum(acc)/max(len(acc),1):.2f}/{args.block_size} same={ar_tok == sp_tok}", flush=True)
    C = list(res["clips"].values())
    if C:
        A = sum(c["ar_total_s"] for c in C); S = sum(c["sp_total_s"] for c in C)
        Ap = sum(c["ar_prefill_s"] for c in C); Sp = sum(c["sp_prefill_s"] for c in C)
        at = sum(c["ar_tokens"] for c in C); st = sum(c["sp_tokens"] for c in C)
        res["summary"] = {"clips": len(C), "ar_tokens_mean": at / len(C), "sp_tokens_mean": st / len(C),
                          "ar_total_s": A, "sp_total_s": S, "e2e_speedup": A / S,
                          "reasoning_speedup": ((st / (S - Sp)) / (at / (A - Ap))),
                          "accept_per_iter": sum(c["accept_sum"] for c in C) / max(sum(c["n_iter"] for c in C), 1),
                          "same_text_frac": sum(c["same_text"] for c in C) / len(C)}
        R.atomic_json(res, args.out_json)
        s = res["summary"]
        print(f"RESULT {args.draft_tag} {gpu_tag}: clips={s['clips']} accept={s['accept_per_iter']:.3f}/{args.block_size} "
              f"e2e={s['e2e_speedup']:.3f}x reasoning={s['reasoning_speedup']:.3f}x ar_tok={s['ar_tokens_mean']:.0f} "
              f"sp_tok={s['sp_tokens_mean']:.0f} same={s['same_text_frac']:.2f}", flush=True)
    print("EVAL_DONE", flush=True)

if __name__ == "__main__":
    main()
