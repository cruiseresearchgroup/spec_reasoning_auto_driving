import argparse, glob, sys, time
import torch

ROOT = "/path/to/workspace"
sys.path.insert(0, f"{ROOT}/code/alpamayo15_repo/scripts/python/training")
sys.path.insert(0, f"{ROOT}/code/alpamayo15_repo/src_eagle")
from train_eagle3_orion import build_eagle3_draft_for_llava, IMG, _CastHead, BOS, DTYPES

EOS = 2
DT, DDT = torch.float16, torch.bfloat16

def slice_past(past, L):
    return tuple((k[:, :, :L, :], v[:, :, :L, :]) for k, v in past)

def build_ctx(embed, d, dev):
    vis = d["vision_embeded"].to(dev, DT).unsqueeze(0)
    r = d["rounds"][-1]
    ctx1 = r["context_ids"].to(dev)
    pieces, id_pieces, prev = [], [], 0
    for pos in (ctx1 == IMG).nonzero(as_tuple=True)[0].tolist():
        if pos > prev:
            pieces.append(embed(ctx1[prev:pos].unsqueeze(0)))
            id_pieces.append(ctx1[prev:pos])
        pieces.append(vis)
        id_pieces.append(torch.zeros(vis.shape[1], dtype=torch.long, device=dev))
        prev = pos + 1
    if prev < ctx1.shape[0]:
        pieces.append(embed(ctx1[prev:].unsqueeze(0)))
        id_pieces.append(ctx1[prev:])
    out_len = int(r["output_ids"].shape[0]) - (1 if int(r["output_ids"][0]) == BOS else 0)
    return torch.cat(pieces, dim=1), torch.cat(id_pieces).unsqueeze(0), out_len

@torch.inference_mode()
def ar_generate(lm, embed, ctx_emb, max_new):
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
        o = lm(inputs_embeds=embed(tok), past_key_values=past, use_cache=True, return_dict=True)
        past = o.past_key_values
        tok = o.logits[:, -1:, :].argmax(-1)
        toks.append(int(tok))
    torch.cuda.synchronize()
    return toks, t_prefill, time.perf_counter() - t0

def _draft_prefill(draft, embed, fc_in, shifted_ids, position_ids, dev):
    L = shifted_ids.shape[1]
    input_emb = embed(shifted_ids).to(fc_in.dtype)
    attn_mask = draft._prepare_decoder_attention_mask(
        torch.ones((1, L), dtype=torch.bool, device=dev), (1, L), input_emb.dtype, dev, 0)
    cache_hidden = [[], []]
    h0, cache_hidden = draft.midlayer(input_emb=input_emb, hidden_states=fc_in,
                                      cache_hidden=cache_hidden, attention_mask=attn_mask,
                                      position_ids=position_ids)
    return h0, cache_hidden

def _chain_step(draft, embed, lm_head, cache_hidden, chain_hidden, next_tok, virtual_pos, L, dev):
    input_emb = embed(next_tok).to(chain_hidden.dtype)
    attn_mask = torch.zeros((1, 1, 1, L), dtype=chain_hidden.dtype, device=dev)
    h, cache_hidden = draft.midlayer(input_emb=input_emb, hidden_states=chain_hidden,
                                     cache_hidden=cache_hidden, attention_mask=attn_mask,
                                     position_ids=virtual_pos)
    return lm_head(draft.norm(h)).argmax(-1), h, cache_hidden

@torch.inference_mode()
def spec_generate(lm, embed, lm_head, draft, tlids, gamma, ctx_emb, ctx_ids, max_new, dev):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out = lm(inputs_embeds=ctx_emb, use_cache=True, output_hidden_states=True, return_dict=True)
    torch.cuda.synchronize(); t_prefill = time.perf_counter() - t0
    past = out.past_key_values
    P = ctx_emb.shape[1]
    h_comm = [out.hidden_states[i + 1].to(DDT) for i in tlids]
    bonus = out.logits[:, -1:, :].argmax(-1)
    del out
    output = bonus.clone()
    n_iter, accepted_total = 0, 0
    t0 = time.perf_counter()
    while output.shape[1] < max_new:
        n_iter += 1
        full = torch.cat([ctx_ids, output[:, :-1]], dim=1) if output.shape[1] > 1 else ctx_ids
        last_bonus = output[:, -1:]
        shifted = torch.cat([full[:, 1:], last_bonus], dim=1)
        L = shifted.shape[1]
        fc_in = draft.fc(torch.cat([h[:, :L, :] for h in h_comm], dim=-1))
        pos = torch.arange(L, device=dev, dtype=torch.long).unsqueeze(0)
        h0, cache_hidden = _draft_prefill(draft, embed, fc_in, shifted, pos, dev)
        last_h = h0[:, -1:, :]
        p0 = lm_head(draft.norm(last_h)).argmax(-1)
        props, chain_h, nxt = [p0], last_h, p0
        vpos = torch.tensor([[L - 1]], device=dev, dtype=torch.long)
        for _ in range(1, gamma):
            pk, chain_h, cache_hidden = _chain_step(draft, embed, lm_head, cache_hidden, chain_h,
                                                    nxt, vpos, L, dev)
            props.append(pk); nxt = pk
        prop = torch.cat(props, dim=1)
        verify_in = torch.cat([last_bonus, prop], dim=1)
        o = lm(inputs_embeds=embed(verify_in), past_key_values=past, use_cache=True,
               output_hidden_states=True, return_dict=True)
        g = o.logits[0].argmax(-1)
        h_ver = [o.hidden_states[i + 1].to(DDT) for i in tlids]
        past = o.past_key_values
        del o
        acc = 0
        for k in range(gamma):
            if int(prop[0, k]) == int(g[k]):
                acc += 1
            else:
                break
        new_bonus = g[acc:acc + 1].view(1, 1)
        commit = torch.cat([prop[:, :acc], new_bonus], dim=1)
        output = torch.cat([output, commit], dim=1)
        accepted_total += acc
        past = slice_past(past, P + output.shape[1] - 1)
        h_comm = [torch.cat([hc, hv[:, :acc + 1, :]], dim=1) for hc, hv in zip(h_comm, h_ver)]
        if EOS in commit[0].tolist():
            break
    torch.cuda.synchronize()
    return output[0].tolist(), t_prefill, time.perf_counter() - t0, n_iter, accepted_total

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orion_llm", default=f"{ROOT}/models/orion/orion_lm_merged_fp16")
    ap.add_argument("--lm_dtype", default="fp16", choices=list(DTYPES))
    ap.add_argument("--draft_dtype", default="bf16", choices=list(DTYPES))
    ap.add_argument("--data_dir", default=f"{ROOT}/data/orion_target_outputs")
    ap.add_argument("--draft_path", required=True)
    ap.add_argument("--target_layer_ids", type=str, default="1,15,28")
    ap.add_argument("--gamma", type=int, default=7, help="chain length per verification (block 8)")
    ap.add_argument("--num_clips", type=int, default=40)
    ap.add_argument("--skip_first", type=int, default=17000)
    ap.add_argument("--max_new_tokens", type=int, default=96)
    ap.add_argument("--rounds", default="all", choices=["all", "last"])
    args = ap.parse_args()
    dev = torch.device("cuda", 0)
    global DT, DDT
    DT, DDT = DTYPES[args.lm_dtype], DTYPES[args.draft_dtype]
    tlids = [int(x) for x in args.target_layer_ids.split(",")]

    from mmcv.utils.llava_llama import LlavaLlamaForCausalLM
    lm = LlavaLlamaForCausalLM.from_pretrained(args.orion_llm, torch_dtype=DT).to(dev).eval()
    for p in lm.parameters():
        p.requires_grad = False
    embed = lm.get_model().embed_tokens
    lm_head = _CastHead(lm.lm_head, DT)

    draft = build_eagle3_draft_for_llava(lm.config, tlids, args.gamma, dtype=DDT).to(dev).eval()
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from hf_ckpt import resolve_checkpoint
    args.draft_path = resolve_checkpoint(args.draft_path)
    ck = torch.load(args.draft_path, map_location="cpu")
    missing, unexpected = draft.load_state_dict(ck.get("state_dict", ck), strict=False)
    print(f"draft loaded: missing={len(missing)} unexpected={len(unexpected)} gamma={args.gamma}", flush=True)
    assert len(missing) == 0, missing[:5]

    files = sorted(glob.glob(f"{args.data_dir}/*.pt"))[args.skip_first:][:args.num_clips]
    A = dict(pf=0.0, dec=0.0, tok=0)
    S = dict(pf=0.0, dec=0.0, tok=0, it=0, acc=0)
    R = {}
    warmed = False
    for fi, f in enumerate(files):
        d_all = torch.load(f, map_location="cpu")
        if d_all.get("vision_embeded") is None:
            continue
        nr = len(d_all["rounds"])
        for ri in (range(nr) if args.rounds == "all" else [nr - 1]):
            d = dict(d_all); d["rounds"] = d_all["rounds"][:ri + 1]
            ctx_emb, ctx_ids, out_len = build_ctx(embed, d, dev)
            mx = min(args.max_new_tokens, max(8, out_len + 8))
            if not warmed:
                ar_generate(lm, embed, ctx_emb, 8)
                spec_generate(lm, embed, lm_head, draft, tlids, args.gamma, ctx_emb, ctx_ids, 8, dev)
                warmed = True
            toks, pf, dec = ar_generate(lm, embed, ctx_emb, mx)
            A["pf"] += pf; A["dec"] += dec; A["tok"] += len(toks)
            toks2, pf2, dec2, it, acc = spec_generate(lm, embed, lm_head, draft, tlids, args.gamma,
                                                      ctx_emb, ctx_ids, mx, dev)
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
