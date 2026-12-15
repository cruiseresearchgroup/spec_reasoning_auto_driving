import argparse, glob, sys, time
import torch

ROOT = "/path/to/workspace"
sys.path.insert(0, f"{ROOT}/code/alpamayo15_repo/scripts/python/training")
from dflash_draft_llama import build_dflash_llama_draft, build_target_layer_ids

IMG = -200
EOS = 2
BOS = 1
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
DT, DDT = torch.float16, torch.bfloat16

def slice_past(past, L):
    return tuple((k[:, :, :L, :], v[:, :, :L, :]) for k, v in past)

def pack_hidden(hidden_states, tlids, lo, hi):
    t = torch.stack([hidden_states[i][:, lo:hi, :] for i in tlids], dim=-1)
    return t.reshape(1, t.shape[1], -1).to(DDT)

def build_ctx(lm, embed, d, dev):
    vis = d["vision_embeded"].to(dev, DT).unsqueeze(0)
    r = d["rounds"][-1]
    ctx1 = r["context_ids"].to(dev)
    pieces, prev = [], 0
    for pos in (ctx1 == IMG).nonzero(as_tuple=True)[0].tolist():
        if pos > prev:
            pieces.append(embed(ctx1[prev:pos].unsqueeze(0)))
        pieces.append(vis)
        prev = pos + 1
    if prev < ctx1.shape[0]:
        pieces.append(embed(ctx1[prev:].unsqueeze(0)))
    out_len = int(r["output_ids"].shape[0]) - (1 if int(r["output_ids"][0]) == BOS else 0)
    return torch.cat(pieces, dim=1), out_len

@torch.inference_mode()
def ar_generate(lm, embed, lm_head, ctx_emb, max_new, dev):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out = lm(inputs_embeds=ctx_emb, use_cache=True, return_dict=True)
    torch.cuda.synchronize(); t_prefill = time.perf_counter() - t0
    past = out.past_key_values
    tok = out.logits[:, -1:, :].argmax(-1)
    toks = [int(tok)]
    t0 = time.perf_counter()
    for _ in range(max_new - 1):
        if toks[-1] == EOS:
            break
        o = lm(inputs_embeds=embed(tok), past_key_values=past,
               use_cache=True, return_dict=True)
        past = o.past_key_values
        tok = o.logits[:, -1:, :].argmax(-1)
        toks.append(int(tok))
    torch.cuda.synchronize()
    return toks, t_prefill, time.perf_counter() - t0

@torch.inference_mode()
def spec_generate(lm, embed, lm_head, draft, tlids, K, ctx_emb, max_new, dev):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out = lm(inputs_embeds=ctx_emb, use_cache=True, output_hidden_states=True,
             return_dict=True)
    torch.cuda.synchronize(); t_prefill = time.perf_counter() - t0
    past = out.past_key_values
    P = ctx_emb.shape[1]
    tgt_ctx = pack_hidden(out.hidden_states, tlids, P - 1, P)
    tok = out.logits[:, -1:, :].argmax(-1)
    toks = [int(tok)]
    n_iter, accepted_total = 0, 0
    t0 = time.perf_counter()
    while len(toks) < max_new and toks[-1] != EOS:
        s = len(toks) - 1
        o1 = lm(inputs_embeds=embed(torch.tensor([[toks[-1]]], device=dev)),
                past_key_values=past, use_cache=True, output_hidden_states=True,
                return_dict=True)
        past = o1.past_key_values
        h_known = pack_hidden(o1.hidden_states, tlids, -1, None)
        tgt_ctx = torch.cat([tgt_ctx, h_known], dim=1)
        g0 = int(o1.logits[0, -1].argmax(-1))
        blk = torch.zeros((1, K), dtype=torch.long, device=dev)
        blk[0, 0] = toks[-1]
        noise = embed(blk).to(DDT)
        q_pos = torch.arange(P + s, P + s + K, device=dev).unsqueeze(0)
        c_pos = torch.arange(P - 1, P + s + 1, device=dev).unsqueeze(0)
        h = draft(noise_embedding=noise, target_hidden=tgt_ctx,
                  q_position_ids=q_pos, ctx_position_ids=c_pos)
        prop = lm_head(h[:, :K - 1, :].to(DT)).argmax(-1)[0]
        n_iter += 1
        if int(prop[0]) != g0:
            toks.append(g0)
            continue
        ver_ids = prop.unsqueeze(0)
        o2 = lm(inputs_embeds=embed(ver_ids), past_key_values=past,
                use_cache=True, output_hidden_states=True, return_dict=True)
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
        accepted_total += acc
        past = slice_past(o2.past_key_values, P + s + 1 + acc)
        if acc > 0:
            hs_new = pack_hidden(o2.hidden_states, tlids, 0, acc)
            tgt_ctx = torch.cat([tgt_ctx, hs_new], dim=1)
        if EOS in commit:
            break
    torch.cuda.synchronize()
    return toks, t_prefill, time.perf_counter() - t0, n_iter, accepted_total

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orion_llm", default=f"{ROOT}/models/orion/orion_lm_merged_fp16")
    ap.add_argument("--lm_dtype", default="fp16", choices=list(DTYPES))
    ap.add_argument("--draft_dtype", default="bf16", choices=list(DTYPES))
    ap.add_argument("--data_dir", default=f"{ROOT}/data/orion_target_outputs")
    ap.add_argument("--draft_ckpt", required=True)
    ap.add_argument("--num_draft_layers", type=int, required=True)
    ap.add_argument("--block_size", type=int, required=True)
    ap.add_argument("--num_clips", type=int, default=40)
    ap.add_argument("--skip_first", type=int, default=17000)
    ap.add_argument("--max_new_tokens", type=int, default=96)
    ap.add_argument("--rounds", default="all", choices=["all", "last"],
                    help="all: every recorded round of each clip (matches eval_orion_draft_accept); "
                         "last: only the final (decision) round, the pre-2026-11-01 behaviour")
    args = ap.parse_args()
    dev = torch.device("cuda", 0)
    global DT, DDT
    DT, DDT = DTYPES[args.lm_dtype], DTYPES[args.draft_dtype]

    from mmcv.utils.llava_llama import LlavaLlamaForCausalLM
    lm = LlavaLlamaForCausalLM.from_pretrained(
        args.orion_llm, torch_dtype=DT).to(dev).eval()
    for p in lm.parameters():
        p.requires_grad = False
    embed = lm.get_model().embed_tokens
    lm_head = lm.lm_head
    tlids = build_target_layer_ids(lm.config.num_hidden_layers, 5)

    draft = build_dflash_llama_draft(
        lm.config, num_draft_layers=args.num_draft_layers,
        block_size=args.block_size, mask_token_id=0, num_target_features=5,
        target_layer_ids=tlids, dtype=DDT).to(dev).eval()
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from hf_ckpt import resolve_checkpoint
    args.draft_ckpt = resolve_checkpoint(args.draft_ckpt)
    ck = torch.load(args.draft_ckpt, map_location="cpu")
    missing, _ = draft.load_state_dict(ck.get("state_dict", ck), strict=False)
    assert not missing, missing[:3]
    print(f"draft loaded ok (K={args.block_size})", flush=True)

    files = sorted(glob.glob(f"{args.data_dir}/*.pt"))[args.skip_first:][:args.num_clips]
    A = dict(pf=0.0, dec=0.0, tok=0)
    S = dict(pf=0.0, dec=0.0, tok=0, it=0, acc=0)
    warmed = False
    R = {}
    for fi, f in enumerate(files):
      d_all = torch.load(f, map_location="cpu")
      if d_all.get("vision_embeded") is None:
          continue
      nr = len(d_all["rounds"])
      for ri in (range(nr) if args.rounds == "all" else [nr - 1]):
        d = dict(d_all); d["rounds"] = d_all["rounds"][:ri + 1]
        ctx_emb, out_len = build_ctx(lm, embed, d, dev)
        mx = min(args.max_new_tokens, max(8, out_len + 8))
        if not warmed:
            ar_generate(lm, embed, lm_head, ctx_emb, 8, dev)
            spec_generate(lm, embed, lm_head, draft, tlids, args.block_size, ctx_emb, 8, dev)
            warmed = True
        toks, pf, dec = ar_generate(lm, embed, lm_head, ctx_emb, mx, dev)
        A["pf"] += pf; A["dec"] += dec; A["tok"] += len(toks)
        toks2, pf2, dec2, it, acc = spec_generate(
            lm, embed, lm_head, draft, tlids, args.block_size, ctx_emb, mx, dev)
        S["pf"] += pf2; S["dec"] += dec2; S["tok"] += len(toks2); S["it"] += it; S["acc"] += acc
        r = R.setdefault(ri, dict(ar_dec=0.0, sp_dec=0.0, ar_tok=0, sp_tok=0, it=0, acc=0))
        r["ar_dec"] += dec; r["sp_dec"] += dec2; r["ar_tok"] += len(toks); r["sp_tok"] += len(toks2)
        r["it"] += it; r["acc"] += acc
        match = sum(a == b for a, b in zip(toks, toks2)) / max(len(toks), 1)
        if (fi + 1) % 10 == 0 and ri == nr - 1:
            print(f"[{fi+1}/{len(files)}] AR {A['tok']}t/{A['dec']:.2f}s | "
                  f"Spec {S['tok']}t/{S['dec']:.2f}s acc/iter={S['acc']/max(S['it'],1):.2f} "
                  f"greedy_match={match:.2f}", flush=True)
    print("=" * 55)
    ar_dec_tps = A["tok"] / max(A["dec"], 1e-9)
    sp_dec_tps = S["tok"] / max(S["dec"], 1e-9)
    print(f"AR:   prefill {A['pf']:.2f}s decode {A['dec']:.2f}s ({A['tok']} tok, {ar_dec_tps:.1f} tok/s)")
    print(f"Spec: prefill {S['pf']:.2f}s decode {S['dec']:.2f}s ({S['tok']} tok, {sp_dec_tps:.1f} tok/s)")
    print(f"ACCEPT_PER_ITER {S['acc']/max(S['it'],1):.3f} (+1 bonus)")
    for ri in sorted(R):
        r = R[ri]
        print(f"ROUND{ri} accept/iter={r['acc']/max(r['it'],1):.3f} "
              f"reasoning_speedup={(r['sp_tok']/max(r['sp_dec'],1e-9))/(r['ar_tok']/max(r['ar_dec'],1e-9)):.3f}x "
              f"tok={r['sp_tok']}")
    print(f"REASONING_SPEEDUP {sp_dec_tps/ar_dec_tps:.3f}x")
    e2e = ((A['pf']+A['dec'])/max(A['tok'],1)) / ((S['pf']+S['dec'])/max(S['tok'],1))
    print(f"E2E_SPEEDUP {e2e:.3f}x")
    print("EVAL_ORION_E2E_DONE")

if __name__ == "__main__":
    main()
