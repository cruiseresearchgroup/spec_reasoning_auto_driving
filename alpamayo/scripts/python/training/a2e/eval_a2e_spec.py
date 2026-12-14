from __future__ import annotations
import argparse, glob, json, os, time
from pathlib import Path
import numpy as np, torch

from alpamayo_r1.models.dflash_draft_cosmos3 import (
    build_draft, vlm_spec_generate_cosmos3, vlm_ar_generate_cosmos3, load_draft_checkpoint, MASK_ID, ANCHOR_ID, IM_END_ID)
from dflash.model import build_target_layer_ids

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_path", required=True)
    ap.add_argument("--draft_path", required=True, nargs="+", help="one or more checkpoints (target loaded once)")
    ap.add_argument("--clips_dir", required=True)
    ap.add_argument("--uuids_file", default=None)
    ap.add_argument("--num_clips", type=int, default=None)
    ap.add_argument("--rope", choices=["1d", "3d"], default=None, help="default: from checkpoint")
    ap.add_argument("--num_draft_layers", type=int, default=None)
    ap.add_argument("--block_size", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--no_ar", action="store_true", help="skip the AR timing pass")
    ap.add_argument("--output_json", required=True, help="path; with several checkpoints a per-ckpt suffix _<run>_<ckpt> is inserted")
    ap.add_argument("--reasoning_only", action="store_true", help="skip clips whose stored output is <NOMINAL>")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.clips_dir, "*.pt")))
    if args.uuids_file:
        s = set(json.load(open(args.uuids_file))); files = [f for f in files if Path(f).stem in s]
    if args.num_clips: files = files[: args.num_clips]
    print(f"[eval] {len(files)} clips", flush=True)

    from alpamayo2_edge.checkpoint import load_model
    model, _ = load_model(args.target_path, device="cuda", dtype="bfloat16", attn_implementation="sdpa"); model.eval()
    cfg = model.config
    ranges = [(cfg.traj_ids["history_id0"], cfg.traj_ids["history_id0"] + cfg.history_vocab_size),
              (cfg.traj_ids["future_id0"], cfg.traj_ids["future_id0"] + cfg.future_vocab_size),
              (IM_END_ID, IM_END_ID + 1)]
    def eval_one(draft_path, out_json):
        ck = load_draft_checkpoint(draft_path)
        rope = args.rope or ck.get("rope", "1d"); L = args.num_draft_layers or ck.get("num_draft_layers", 2)
        bs = args.block_size or ck.get("block_size", 16)
        tlids = ck.get("target_layer_ids") or build_target_layer_ids(cfg.vlm_config.text_config.num_hidden_layers, ck.get("num_target_features", 5))
        draft = build_draft(model, rope, num_draft_layers=L, block_size=bs, mask_token_id=MASK_ID, target_layer_ids=tlids).cuda().eval()
        msg = draft.load_state_dict(ck["state_dict"], strict=False)
        print(f"[eval] {draft_path}: draft {rope} L{L} b{bs} tlids={tlids} missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}", flush=True)
        assert len(msg.missing_keys) == 0, msg.missing_keys
        recs = []; t_ar = t_sp = 0.0; n_ar = n_sp = 0
        for fi, f in enumerate(files):
            d = torch.load(f, weights_only=False)
            stored = d["output_token_ids"].reshape(-1).tolist()
            nominal = "<NOMINAL>" in d.get("cot_text", "")
            if args.reasoning_only and nominal: continue
            inputs = {"input_ids": d["prompt_input_ids"].reshape(1, -1).cuda(),
                      "pixel_values": d["pixel_values"].cuda(), "image_grid_thw": d["image_grid_thw"].reshape(-1, 3).cuda(),
                      "mm_token_type_ids": d["mm_token_type_ids"].reshape(1, -1).long().cuda()}
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
            if fi == 0:
                vlm_spec_generate_cosmos3(model, draft, inputs, max_new_tokens=args.max_new_tokens, rope=rope, block_token_ranges=ranges)
                if not args.no_ar: vlm_ar_generate_cosmos3(model, inputs, max_new_tokens=args.max_new_tokens, block_token_ranges=ranges)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            sp = vlm_spec_generate_cosmos3(model, draft, inputs, max_new_tokens=args.max_new_tokens, rope=rope, block_token_ranges=ranges)
            torch.cuda.synchronize(); dt_sp = time.perf_counter() - t0
            sp_ids = sp["output_ids"][0, sp["num_input_tokens"]:].tolist()
            rec = {"clip_id": d["clip_id"], "nominal": nominal, "n_gen_spec": len(sp_ids), "n_iters": sp["n_iters"],
                   "acceptance_lengths": sp["acceptance_lengths"], "spec_s": dt_sp, "spec_prefill_s": sp["prefill_s"],
                   "spec_eq_stored": sp_ids == stored, "stored_len": len(stored)}
            if not args.no_ar:
                torch.cuda.synchronize(); t0 = time.perf_counter()
                ar = vlm_ar_generate_cosmos3(model, inputs, max_new_tokens=args.max_new_tokens, block_token_ranges=ranges)
                torch.cuda.synchronize(); dt_ar = time.perf_counter() - t0
                ar_ids = ar["output_ids"][0, ar["num_input_tokens"]:].tolist()
                rec.update({"ar_s": dt_ar, "ar_prefill_s": ar["prefill_s"], "n_gen_ar": len(ar_ids), "spec_eq_ar": ar_ids == sp_ids, "ar_eq_stored": ar_ids == stored})
                t_ar += dt_ar; n_ar += len(ar_ids)
            t_sp += dt_sp; n_sp += len(sp_ids)
            recs.append(rec)
            if len(recs) <= 2 or len(recs) % 50 == 0:
                print(f"[eval] {len(recs)} acc={np.mean(rec['acceptance_lengths']):.2f} n={len(sp_ids)} eq_stored={rec['spec_eq_stored']} "
                      f"spec={dt_sp:.2f}s ar={rec.get('ar_s', 0):.2f}s | {model.tokenizer.decode(sp_ids, skip_special_tokens=False)[:100]!r}", flush=True)

        def agg(rs):
            if not rs: return None
            acc = [a for r in rs for a in r["acceptance_lengths"]]
            tsp = sum(r["spec_s"] for r in rs); tar = sum(r.get("ar_s", 0) for r in rs)
            dsp = sum(r["spec_s"] - r["spec_prefill_s"] for r in rs); dar = sum(r.get("ar_s", 0) - r.get("ar_prefill_s", 0) for r in rs)
            return {"n_clips": len(rs), "avg_iter_tokens": float(np.mean(acc)) if acc else 0.0,
                    "reason_speedup": (dar / dsp) if (dsp > 0 and dar > 0) else None,
                    "ar_decode_ms_per_tok": 1000 * dar / max(sum(r.get("n_gen_ar", 0) for r in rs), 1) if dar else None,
                    "spec_decode_s_per_clip": dsp / len(rs), "ar_decode_s_per_clip": dar / len(rs) if dar else None,
                    "prefill_s_per_clip": float(np.mean([r["spec_prefill_s"] for r in rs])),
                    "avg_iter_tokens_per_clip": float(np.mean([np.mean(r["acceptance_lengths"]) for r in rs])),
                    "mean_gen_len": float(np.mean([r["n_gen_spec"] for r in rs])),
                    "spec_eq_stored_frac": float(np.mean([r["spec_eq_stored"] for r in rs])),
                    "total_spec_s": tsp, "total_ar_s": tar, "speedup": (tar / tsp) if (tsp > 0 and tar > 0) else None}
        out = {"num_clips_evaluated": len(recs), "draft_path": draft_path, "rope": rope, "num_draft_layers": L,
               "block_size": bs, "target_layer_ids": tlids, "gpu": torch.cuda.get_device_name(0),
               "all": agg(recs), "reasoning": agg([r for r in recs if not r["nominal"]]), "nominal": agg([r for r in recs if r["nominal"]]),
               "spec_eq_ar_frac": float(np.mean([r["spec_eq_ar"] for r in recs])) if (recs and not args.no_ar) else None,
               "records": recs}
        a = out["all"] or {}
        out.update({k: a.get(k) for k in ("avg_iter_tokens", "speedup", "reason_speedup", "mean_gen_len", "spec_eq_stored_frac")})
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        json.dump(out, open(out_json, "w"), indent=1)
        print("RESULT", json.dumps({k: v for k, v in out.items() if k not in ("records",)}), flush=True)
        del draft; torch.cuda.empty_cache()

    for dp in args.draft_path:
        if len(args.draft_path) == 1:
            oj = args.output_json
        else:
            base, ext = os.path.splitext(args.output_json)
            oj = f"{base}_{Path(dp).parent.name}_{Path(dp).stem}{ext or '.json'}"
        if os.path.exists(oj) and os.path.getsize(oj) > 0:
            print(f"[eval] skip existing {oj}"); continue
        eval_one(dp, oj)

if __name__ == "__main__":
    main()
