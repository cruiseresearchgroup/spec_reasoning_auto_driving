import argparse, glob, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, LlamaForCausalLM
from transformers.cache_utils import DynamicCache

IMG = -200
EOS = 2
BOS = 1
DT, DDT = torch.float16, torch.bfloat16
T_START = time.time()

def sync():
    torch.cuda.synchronize()

def pack_hidden(hidden_states, tlids, lo, hi):
    t = torch.stack([hidden_states[i][:, lo:hi, :] for i in tlids], dim=-1)
    return t.reshape(1, t.shape[1], -1).to(DDT)

def build_ctx(embed, vision, round_rec, dev):
    vis = vision.to(dev, DT).unsqueeze(0)
    ctx1 = round_rec["context_ids"].to(dev)
    pieces, prev = [], 0
    for pos in (ctx1 == IMG).nonzero(as_tuple=True)[0].tolist():
        if pos > prev:
            pieces.append(embed(ctx1[prev:pos].unsqueeze(0)))
        pieces.append(vis)
        prev = pos + 1
    if prev < ctx1.shape[0]:
        pieces.append(embed(ctx1[prev:].unsqueeze(0)))
    out_ids = round_rec["output_ids"].tolist()
    if out_ids and out_ids[0] == BOS:
        out_ids = out_ids[1:]
    return torch.cat(pieces, dim=1), out_ids

@torch.inference_mode()
def ar_generate(lm, embed, ctx_emb, max_new, dev):
    past = DynamicCache()
    sync(); t0 = time.perf_counter()
    out = lm(inputs_embeds=ctx_emb, past_key_values=past, use_cache=True, return_dict=True)
    sync(); t_pf = time.perf_counter() - t0
    tok = out.logits[:, -1:, :].argmax(-1)
    toks = [int(tok)]
    t0 = time.perf_counter()
    for _ in range(max_new - 1):
        if toks[-1] == EOS:
            break
        o = lm(inputs_embeds=embed(tok), past_key_values=past, use_cache=True, return_dict=True)
        tok = o.logits[:, -1:, :].argmax(-1)
        toks.append(int(tok))
    sync()
    return toks, t_pf * 1000, (time.perf_counter() - t0) * 1000

@torch.inference_mode()
def spec_generate(lm, embed, lm_head, draft, tlids, K, ctx_emb, max_new, dev):
    past = DynamicCache()
    sync(); t0 = time.perf_counter()
    out = lm(inputs_embeds=ctx_emb, past_key_values=past, use_cache=True, output_hidden_states=True, return_dict=True)
    sync(); t_pf = time.perf_counter() - t0
    P = ctx_emb.shape[1]
    tgt_ctx = pack_hidden(out.hidden_states, tlids, P - 1, P)
    tok = out.logits[:, -1:, :].argmax(-1)
    toks = [int(tok)]
    n_iter, accepted_total, acc_list = 0, 0, []
    t0 = time.perf_counter()
    while len(toks) < max_new and toks[-1] != EOS:
        s = len(toks) - 1
        o1 = lm(inputs_embeds=embed(torch.tensor([[toks[-1]]], device=dev)), past_key_values=past,
                use_cache=True, output_hidden_states=True, return_dict=True)
        h_known = pack_hidden(o1.hidden_states, tlids, -1, None)
        tgt_ctx = torch.cat([tgt_ctx, h_known], dim=1)
        g0 = int(o1.logits[0, -1].argmax(-1))
        blk = torch.zeros((1, K), dtype=torch.long, device=dev)
        blk[0, 0] = toks[-1]
        noise = embed(blk).to(DDT)
        q_pos = torch.arange(P + s, P + s + K, device=dev).unsqueeze(0)
        c_pos = torch.arange(P - 1, P + s + 1, device=dev).unsqueeze(0)
        h = draft(noise_embedding=noise, target_hidden=tgt_ctx, q_position_ids=q_pos, ctx_position_ids=c_pos)
        prop = lm_head(h[:, :K - 1, :].to(DT)).argmax(-1)[0]
        n_iter += 1
        if int(prop[0]) != g0:
            toks.append(g0); acc_list.append(0)
            continue
        ver_ids = prop.unsqueeze(0)
        o2 = lm(inputs_embeds=embed(ver_ids), past_key_values=past, use_cache=True,
                output_hidden_states=True, return_dict=True)
        g = o2.logits[0].argmax(-1)
        acc = 1
        for j in range(K - 2):
            if int(prop[j + 1]) == int(g[j]):
                acc += 1
            else:
                break
        bonus = int(g[acc - 1])
        commit = [int(x) for x in prop[:acc]] + [bonus]
        toks.extend(commit)
        accepted_total += acc; acc_list.append(acc)
        past.crop(P + s + 1 + acc)
        if acc > 0:
            tgt_ctx = torch.cat([tgt_ctx, pack_hidden(o2.hidden_states, tlids, 0, acc)], dim=1)
        if EOS in commit:
            break
    sync()
    return toks, t_pf * 1000, (time.perf_counter() - t0) * 1000, n_iter, accepted_total, acc_list

def atomic_json(obj, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code_root", required=True, help="dir containing orion_src/dflash_draft_llama.py")
    ap.add_argument("--pack_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--lm_path", required=True)
    ap.add_argument("--draft_path", required=True)
    ap.add_argument("--draft_tag", default="dflash_L4_b16_flatrope_sft")
    ap.add_argument("--num_draft_layers", type=int, default=4)
    ap.add_argument("--block_size", type=int, default=16)
    ap.add_argument("--stride", type=int, default=4, help="decision every N frames (10 Hz -> 4 = 0.4 s)")
    ap.add_argument("--max_decisions", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=320)
    ap.add_argument("--verify", action="store_true", help="also report AR greedy == recorded ORION output")
    ap.add_argument("--time_budget_s", type=float, default=1e9)
    ap.add_argument("--gpu_tag", default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.code_root) / "orion_src"))
    from dflash_draft_llama import build_dflash_llama_draft, build_target_layer_ids

    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_tag = args.gpu_tag or gpu_name.replace("NVIDIA ", "").replace(" ", "_")
    print(f"gpu={gpu_name} tag={gpu_tag} torch={torch.__version__}", flush=True)
    lm = LlamaForCausalLM.from_pretrained(args.lm_path, dtype=DT).to(dev).eval()
    print(f"[attn] {lm.config._attn_implementation}", flush=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.lm_path, use_fast=False)
    except Exception as e:
        print("tokenizer unavailable:", e); tokenizer = None
    embed = lm.get_input_embeddings()
    lm_head = lm.lm_head
    tlids = build_target_layer_ids(lm.config.num_hidden_layers, 5)
    draft = build_dflash_llama_draft(lm.config, num_draft_layers=args.num_draft_layers, block_size=args.block_size,
                                     mask_token_id=0, num_target_features=5, target_layer_ids=tlids, dtype=DDT).to(dev).eval()
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from hf_ckpt import resolve_checkpoint
    args.draft_path = resolve_checkpoint(args.draft_path)
    ck = torch.load(args.draft_path, map_location="cpu", weights_only=False)
    missing, unexpected = draft.load_state_dict(ck.get("state_dict", ck), strict=False)
    print(f"[draft] {args.draft_path} L={args.num_draft_layers} K={args.block_size} tlids={tlids} missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    assert not missing
    K = args.block_size

    pack = Path(args.pack_dir)
    meta = json.load(open(pack / "meta.json"))
    od = Path(args.out_dir) / pack.name
    od.mkdir(parents=True, exist_ok=True)
    if not (od / "meta.json").exists():
        json.dump(meta, open(od / "meta.json", "w"))
    dec_p = od / "decisions.json"
    decisions = json.load(open(dec_p)) if dec_p.exists() else {}
    files = sorted(glob.glob(str(pack / "lm" / "k*.pt")))
    sel = files[:: args.stride]
    if args.max_decisions:
        sel = sel[: args.max_decisions]
    print(f"pack {pack.name}: {len(files)} frames, {len(sel)} decisions (stride {args.stride})", flush=True)
    warmed = False
    for k, f in enumerate(sel):
        if str(k) in decisions and "error" not in decisions[str(k)]:
            continue
        if time.time() - T_START > args.time_budget_s:
            print("TIME_BUDGET"); break
        d = torch.load(f, map_location="cpu", weights_only=False)
        rec = {"k": k, "frame_idx": d.get("frame_idx", k * args.stride), "j": d.get("j", k * args.stride),
               "gpu": gpu_name, "gpu_tag": gpu_tag, "target": "orion", "draft": args.draft_tag, "rounds": []}
        try:
            if d.get("vision_embeded") is None:
                raise RuntimeError("no vision_embeded")
            for ri, rr in enumerate(d["rounds"]):
                ctx_emb, ref_ids = build_ctx(embed, d["vision_embeded"], rr, dev)
                mx = min(args.max_new_tokens, max(8, len(ref_ids) + 8))
                if not warmed:
                    for _ in range(2):
                        ar_generate(lm, embed, ctx_emb, 8, dev)
                        spec_generate(lm, embed, lm_head, draft, tlids, K, ctx_emb, 8, dev)
                    warmed = True
                ar_toks, ar_pf, ar_dec = ar_generate(lm, embed, ctx_emb, mx, dev)
                sp_toks, sp_pf, sp_dec, n_it, acc_tot, acc_list = spec_generate(lm, embed, lm_head, draft, tlids, K, ctx_emb, mx, dev)
                if EOS in sp_toks:
                    sp_toks = sp_toks[: sp_toks.index(EOS) + 1]
                if EOS in ar_toks:
                    ar_toks = ar_toks[: ar_toks.index(EOS) + 1]
                rnd = {"ri": ri, "ctx_tokens": int(ctx_emb.shape[1]), "ar_prefill_ms": ar_pf, "ar_decode_ms": ar_dec,
                       "sp_prefill_ms": sp_pf, "sp_decode_ms": sp_dec, "n_tokens_ar": len(ar_toks), "n_tokens_sp": len(sp_toks),
                       "n_iters": n_it, "accepted_total": acc_tot, "avg_accept": (acc_tot / n_it) if n_it else 0.0,
                       "same_text": ar_toks == sp_toks, "match_ref": ar_toks[:len(ref_ids)] == ref_ids[:len(ar_toks)],
                       "tokens_ar": ar_toks, "tokens_sp": sp_toks,
                       "text_ar": tokenizer.decode(ar_toks, skip_special_tokens=True) if tokenizer else None,
                       "text_sp": tokenizer.decode(sp_toks, skip_special_tokens=True) if tokenizer else None,
                       "text_ref": d.get("texts", [None] * (ri + 1))[ri]}
                rec["rounds"].append(rnd)
            R = rec["rounds"]
            pf = float(np.mean([r["ar_prefill_ms"] for r in R]))
            rec.update({
                "n_rounds": len(R), "prefill_ms": sum(r["ar_prefill_ms"] for r in R),
                "ar_reason_ms": sum(r["ar_decode_ms"] for r in R), "sp_reason_ms": sum(r["sp_decode_ms"] for r in R),
                "e2e_ar_ms": sum(r["ar_prefill_ms"] + r["ar_decode_ms"] for r in R),
                "e2e_sp_ms": sum(r["sp_prefill_ms"] + r["sp_decode_ms"] for r in R),
                "diffusion_ms": 0.0,
                "n_tokens_ar": sum(r["n_tokens_ar"] for r in R), "n_tokens_sp": sum(r["n_tokens_sp"] for r in R),
                "n_iters": sum(r["n_iters"] for r in R),
                "avg_accept": (sum(r["accepted_total"] for r in R) / max(1, sum(r["n_iters"] for r in R))),
                "same_text": all(r["same_text"] for r in R),
                "coc_ar": R[-1]["text_ar"] or R[-1]["text_ref"], "coc_sp": R[-1]["text_sp"] or R[-1]["text_ref"],
                "pred_xyz": None,
            })
            rec["speedup_reason"] = rec["ar_reason_ms"] / max(rec["sp_reason_ms"], 1e-6)
            rec["speedup_e2e"] = rec["e2e_ar_ms"] / max(rec["e2e_sp_ms"], 1e-6)
            print(f"  k={k:02d} f={rec['frame_idx']} rounds={len(R)} pre={rec['prefill_ms']:.0f} ar={rec['ar_reason_ms']:.0f} "
                  f"sp={rec['sp_reason_ms']:.0f} e2e {rec['e2e_ar_ms']:.0f}->{rec['e2e_sp_ms']:.0f} ({rec['speedup_e2e']:.2f}x, "
                  f"reason {rec['speedup_reason']:.1f}x, acc {rec['avg_accept']:.1f}/{K-1}, same={rec['same_text']}, "
                  f"ref={all(r['match_ref'] for r in R)}) | {str(rec['coc_ar'])[:80]!r}", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            if not warmed:
                raise
        decisions[str(k)] = rec
        atomic_json(decisions, dec_p)
    ok = [r for r in decisions.values() if "error" not in r]
    if ok:
        summ = {kk: float(np.mean([r[kk] for r in ok])) for kk in
                ("prefill_ms", "ar_reason_ms", "sp_reason_ms", "e2e_ar_ms", "e2e_sp_ms", "speedup_reason", "speedup_e2e",
                 "avg_accept", "n_tokens_ar", "n_rounds")}
        summ.update({"cid": meta["cid"], "n_decisions": len(ok), "gpu": gpu_name, "gpu_tag": gpu_tag, "target": "orion",
                     "draft": args.draft_tag, "stride": args.stride, "torch": torch.__version__,
                     "same_text_frac": float(np.mean([r["same_text"] for r in ok])),
                     "ref_match_frac": float(np.mean([all(x["match_ref"] for x in r["rounds"]) for r in ok]))})
        atomic_json(summ, od / "summary.json")
        print("SUMMARY", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summ.items()}))
    print("ALL_DONE")

if __name__ == "__main__":
    main()
