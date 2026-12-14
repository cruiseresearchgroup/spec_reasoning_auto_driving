from __future__ import annotations
import argparse, glob, json, os, time
from pathlib import Path
import numpy as np, torch

from alpamayo_r1.models.dflash_draft_cosmos3 import (
    build_draft, vlm_spec_generate_cosmos3, vlm_ar_generate_cosmos3, load_draft_checkpoint, MASK_ID, ANCHOR_ID, IM_END_ID)
from dflash.model import build_target_layer_ids

def first_div(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]: return i
    return None if len(a) == len(b) else n

@torch.inference_mode()
def margin_at(model, inputs, prefix_ids, ranges):
    vlm = model.vlm
    ids = torch.cat([inputs["input_ids"], torch.tensor([prefix_ids], device=inputs["input_ids"].device, dtype=torch.long)], 1) \
        if prefix_ids else inputs["input_ids"]
    mm = torch.cat([inputs["mm_token_type_ids"], torch.zeros((1, len(prefix_ids)), dtype=inputs["mm_token_type_ids"].dtype,
                                                           device=ids.device)], 1) if prefix_ids else inputs["mm_token_type_ids"]
    vlm.model.rope_deltas = None
    out = vlm(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=inputs["pixel_values"],
              image_grid_thw=inputs["image_grid_thw"], mm_token_type_ids=mm, logits_to_keep=1, return_dict=True)
    lg = out.logits[0, -1].float()
    for lo, hi in ranges: lg[lo:hi] = -torch.inf
    v, ix = lg.topk(3)
    return ix.tolist(), v.tolist()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_path", required=True)
    ap.add_argument("--draft_path", required=True)
    ap.add_argument("--clips_dir", required=True)
    ap.add_argument("--uuids_file", default=None)
    ap.add_argument("--num_clips", type=int, default=None)
    ap.add_argument("--reasoning_only", action="store_true")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--repeat", type=int, default=1, help="timing repeats per clip (min of totals is kept)")
    ap.add_argument("--out", required=True, help="output prefix (writes .jsonl and .md)")
    ap.add_argument("--n_full_listing", type=int, default=40, help="clips listed in full in the .md")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.clips_dir, "*.pt")))
    if args.uuids_file:
        s = set(json.load(open(args.uuids_file))); files = [f for f in files if Path(f).stem in s]
    if args.num_clips: files = files[: args.num_clips]
    print(f"[audit] {len(files)} clips", flush=True)

    from alpamayo2_edge.checkpoint import load_model
    model, _ = load_model(args.target_path, device="cuda", dtype="bfloat16", attn_implementation="sdpa"); model.eval()
    cfg = model.config; tok = model.tokenizer
    ranges = [(cfg.traj_ids["history_id0"], cfg.traj_ids["history_id0"] + cfg.history_vocab_size),
              (cfg.traj_ids["future_id0"], cfg.traj_ids["future_id0"] + cfg.future_vocab_size), (IM_END_ID, IM_END_ID + 1)]
    ck = load_draft_checkpoint(args.draft_path)
    rope = ck.get("rope", "1d"); L = ck.get("num_draft_layers", 2); bs = ck.get("block_size", 16)
    tlids = ck.get("target_layer_ids") or build_target_layer_ids(cfg.vlm_config.text_config.num_hidden_layers, ck.get("num_target_features", 5))
    draft = build_draft(model, rope, num_draft_layers=L, block_size=bs, mask_token_id=MASK_ID, target_layer_ids=tlids).cuda().eval()
    msg = draft.load_state_dict(ck["state_dict"], strict=False); assert not msg.missing_keys, msg.missing_keys
    gpu = torch.cuda.get_device_name(0)
    print(f"[audit] draft {rope} L{L} b{bs} on {gpu}", flush=True)

    dec = lambda ids: tok.decode(ids, skip_special_tokens=False)
    recs = []
    out_jsonl = open(args.out + ".jsonl", "w")
    for fi, f in enumerate(files):
        d = torch.load(f, weights_only=False)
        stored = d["output_token_ids"].reshape(-1).tolist()
        nominal = "<NOMINAL>" in d.get("cot_text", "")
        if args.reasoning_only and nominal: continue
        inputs = {"input_ids": d["prompt_input_ids"].reshape(1, -1).cuda(), "pixel_values": d["pixel_values"].cuda(),
                  "image_grid_thw": d["image_grid_thw"].reshape(-1, 3).cuda(),
                  "mm_token_type_ids": d["mm_token_type_ids"].reshape(1, -1).long().cuda()}
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        if fi == 0:
            for _ in range(2):
                vlm_spec_generate_cosmos3(model, draft, inputs, max_new_tokens=args.max_new_tokens, rope=rope, block_token_ranges=ranges)
                vlm_ar_generate_cosmos3(model, inputs, max_new_tokens=args.max_new_tokens, block_token_ranges=ranges)
        best = None
        for _ in range(args.repeat):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            sp = vlm_spec_generate_cosmos3(model, draft, inputs, max_new_tokens=args.max_new_tokens, rope=rope, block_token_ranges=ranges)
            torch.cuda.synchronize(); dt_sp = time.perf_counter() - t0
            torch.cuda.synchronize(); t0 = time.perf_counter()
            ar = vlm_ar_generate_cosmos3(model, inputs, max_new_tokens=args.max_new_tokens, block_token_ranges=ranges)
            torch.cuda.synchronize(); dt_ar = time.perf_counter() - t0
            if best is None or dt_sp + dt_ar < best[0]: best = (dt_sp + dt_ar, sp, dt_sp, ar, dt_ar)
        _, sp, dt_sp, ar, dt_ar = best
        sp_ids = sp["output_ids"][0, sp["num_input_tokens"]:].tolist(); ar_ids = ar["output_ids"][0, ar["num_input_tokens"]:].tolist()
        acc = [int(a) for a in sp["acceptance_lengths"]]
        spans, pos = [], 0
        for a in acc:
            seg = sp_ids[pos:pos + a]; pos += a
            if seg: spans.append(dec(seg))
            if pos >= len(sp_ids): break
        rec = {"clip_id": d["clip_id"], "nominal": nominal, "nav_text": d.get("nav_text"),
               "text_stored": dec(stored), "text_ar": dec(ar_ids), "text_spec": dec(sp_ids), "spec_spans": spans,
               "ids_stored": stored, "ids_ar": ar_ids, "ids_spec": sp_ids, "acceptance_lengths": acc, "n_iters": len(acc),
               "n_tok_spec": len(sp_ids), "n_tok_ar": len(ar_ids), "n_tok_stored": len(stored),
               "spec_eq_ar": sp_ids == ar_ids, "spec_eq_stored": sp_ids == stored, "ar_eq_stored": ar_ids == stored,
               "prefill_ms": 1000 * ar["prefill_s"], "sp_prefill_ms": 1000 * sp["prefill_s"],
               "ar_decode_ms": 1000 * (dt_ar - ar["prefill_s"]), "sp_decode_ms": 1000 * (dt_sp - sp["prefill_s"]),
               "ar_total_ms": 1000 * dt_ar, "sp_total_ms": 1000 * dt_sp, "gpu": gpu}
        rec["decode_speedup"] = rec["ar_decode_ms"] / max(rec["sp_decode_ms"], 1e-6)
        rec["e2e_speedup"] = rec["ar_total_ms"] / max(rec["sp_total_ms"], 1e-6)
        rec["ar_ms_per_tok"] = rec["ar_decode_ms"] / max(len(ar_ids), 1)
        rec["sp_ms_per_iter"] = rec["sp_decode_ms"] / max(len(acc), 1)
        for a_name, a_ids, b_name, b_ids in (("spec", sp_ids, "ar", ar_ids), ("ar", ar_ids, "stored", stored)):
            i = first_div(a_ids, b_ids)
            if i is None: continue
            ids3, v3 = margin_at(model, inputs, a_ids[:i], ranges)
            ta = a_ids[i] if i < len(a_ids) else None; tb = b_ids[i] if i < len(b_ids) else None
            rec[f"div_{a_name}_{b_name}"] = {"pos": i, f"tok_{a_name}": dec([ta]) if ta is not None else None,
                                             f"tok_{b_name}": dec([tb]) if tb is not None else None,
                                             "top3_ids": ids3, "top3_logits": v3, "top2_margin": v3[0] - v3[1],
                                             "common_prefix": dec(a_ids[:i])}
        recs.append(rec); out_jsonl.write(json.dumps(rec) + "\n"); out_jsonl.flush()
        if len(recs) <= 3 or len(recs) % 25 == 0:
            print(f"[audit] {len(recs)} {d['clip_id'][:8]} n={len(sp_ids)} it={len(acc)} acc={np.mean(acc):.2f} "
                  f"ar={rec['ar_decode_ms']:.0f}ms sp={rec['sp_decode_ms']:.0f}ms x{rec['decode_speedup']:.2f} eq_ar={rec['spec_eq_ar']} | {rec['text_spec'][:90]!r}", flush=True)
    out_jsonl.close()

    R = [r for r in recs if not r["nominal"]]; N = [r for r in recs if r["nominal"]]
    def pooled(S):
        if not S: return {}
        dar = sum(r["ar_decode_ms"] for r in S); dsp = sum(r["sp_decode_ms"] for r in S)
        return {"n": len(S), "decode_x": dar / dsp, "e2e_x": sum(r["ar_total_ms"] for r in S) / sum(r["sp_total_ms"] for r in S),
                "acc": sum(sum(r["acceptance_lengths"]) for r in S) / sum(r["n_iters"] for r in S),
                "eff_acc": sum(r["n_tok_spec"] for r in S) / sum(r["n_iters"] for r in S),
                "ar_ms_tok": dar / sum(r["n_tok_ar"] for r in S), "sp_ms_iter": dsp / sum(r["n_iters"] for r in S),
                "med_x": float(np.median([r["decode_speedup"] for r in S])), "min_x": min(r["decode_speedup"] for r in S),
                "slower": sum(r["decode_speedup"] < 1 for r in S), "eq_ar": sum(r["spec_eq_ar"] for r in S),
                "eq_stored": sum(r["spec_eq_stored"] for r in S), "ar_eq_stored": sum(r["ar_eq_stored"] for r in S),
                "mean_len": float(np.mean([r["n_tok_spec"] for r in S]))}
    md = [f"# A2E speculative decoding audit — {Path(args.draft_path).name} on {gpu}", "",
          f"clips {len(recs)} (reasoning {len(R)}, nominal {len(N)}); timing repeats {args.repeat}; block {bs}; draft {rope} L{L}", ""]
    for name, S in (("reasoning", R), ("nominal", N), ("all", recs)):
        p = pooled(S)
        if not p: continue
        md.append(f"**{name}** n={p['n']}: decode speedup pooled {p['decode_x']:.2f}x (median per clip {p['med_x']:.2f}x, min {p['min_x']:.2f}x, "
                  f"{p['slower']} clips slower), e2e {p['e2e_x']:.2f}x, accepted/step {p['acc']:.2f} (effective {p['eff_acc']:.2f}), "
                  f"AR {p['ar_ms_tok']:.1f} ms/token, spec {p['sp_ms_iter']:.1f} ms/step, mean len {p['mean_len']:.1f}; "
                  f"spec==AR {p['eq_ar']}/{p['n']}, spec==stored {p['eq_stored']}/{p['n']}, AR==stored {p['ar_eq_stored']}/{p['n']}")
        md.append("")
    md += ["## Per-clip table (reasoning clips, sorted by decode speedup)", "",
           "| clip | nav | tok | steps | acc | AR ms | spec ms | decode x | e2e x | spec==AR | spec==stored |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(R, key=lambda r: r["decode_speedup"]):
        md.append(f"| {r['clip_id'][:8]} | {r['nav_text']} | {r['n_tok_spec']} | {r['n_iters']} | {np.mean(r['acceptance_lengths']):.2f} | "
                  f"{r['ar_decode_ms']:.0f} | {r['sp_decode_ms']:.0f} | {r['decode_speedup']:.2f} | {r['e2e_speedup']:.2f} | "
                  f"{'yes' if r['spec_eq_ar'] else 'NO'} | {'yes' if r['spec_eq_stored'] else 'no'} |")
    md += ["", "## Mismatches (first diverging position, target top-3 after the common prefix)", ""]
    for r in recs:
        for k in ("div_spec_ar", "div_ar_stored"):
            if k in r:
                dv = r[k]; a, b = k.split("_")[1:]
                md.append(f"- **{r['clip_id'][:8]}** {k}: pos {dv['pos']} {a}={dv.get('tok_' + a)!r} vs {b}={dv.get('tok_' + b)!r}, "
                          f"top-3 logits {[round(v, 3) for v in dv['top3_logits']]} ({[dec([i]) for i in dv['top3_ids']]}), top-2 margin {dv['top2_margin']:.3f}")
                md.append(f"  - {a}: {r['text_' + a]!r}"); md.append(f"  - {b}: {r['text_' + b]!r}")
    md += ["", f"## Full listing (first {args.n_full_listing} reasoning clips, in file order)", ""]
    for r in R[: args.n_full_listing]:
        md += [f"### {r['clip_id']} — nav '{r['nav_text']}' — {r['n_tok_spec']} tokens in {r['n_iters']} steps, acc {r['acceptance_lengths']}, "
               f"AR {r['ar_decode_ms']:.0f} ms vs spec {r['sp_decode_ms']:.0f} ms ({r['decode_speedup']:.2f}x), prefill {r['prefill_ms']:.0f} ms",
               f"- stored: {r['text_stored']!r}", f"- AR    : {r['text_ar']!r}", f"- spec  : {r['text_spec']!r}",
               f"- spec per step: " + " ‖ ".join(repr(s) for s in r["spec_spans"]), ""]
    open(args.out + ".md", "w").write("\n".join(md))
    print("RESULT", json.dumps({"reasoning": pooled(R), "nominal": pooled(N)}), flush=True)

if __name__ == "__main__":
    main()
