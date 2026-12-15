import argparse, glob, os, sys
import torch
import torch.nn.functional as F

ROOT = "/path/to/workspace"
sys.path.insert(0, f"{ROOT}/code/alpamayo15_repo/scripts/python/training")
sys.path.insert(0, f"{ROOT}/code/alpamayo15_repo/src_eagle")
from train_eagle3_orion import build_eagle3_draft_for_llava, IMG, _CastHead, BOS, DTYPES
from eagle3_draft import _shift_left

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft_path", required=True)
    ap.add_argument("--data_dir", default=f"{ROOT}/data/orion_target_outputs")
    ap.add_argument("--orion_llm", default=f"{ROOT}/models/orion/orion_lm_merged_fp16")
    ap.add_argument("--lm_dtype", default="fp16", choices=list(DTYPES))
    ap.add_argument("--draft_dtype", default="bf16", choices=list(DTYPES))
    ap.add_argument("--target_layer_ids", type=str, default="1,15,28")
    ap.add_argument("--rollout_length", type=int, default=7)
    ap.add_argument("--num_clips", type=int, default=100)
    ap.add_argument("--skip_first", type=int, default=17000)
    args = ap.parse_args()

    dev = torch.device("cuda", 0)
    tlids = [int(x) for x in args.target_layer_ids.split(",")]

    from mmcv.utils.llava_llama import LlavaLlamaForCausalLM
    DT, DDT = DTYPES[args.lm_dtype], DTYPES[args.draft_dtype]
    lm = LlavaLlamaForCausalLM.from_pretrained(
        args.orion_llm, torch_dtype=DT).to(dev).eval()
    for p in lm.parameters():
        p.requires_grad = False
    embed = lm.get_model().embed_tokens
    lm_head = _CastHead(lm.lm_head, DT)

    draft = build_eagle3_draft_for_llava(lm.config, tlids, args.rollout_length, dtype=DDT).to(dev).eval()
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from hf_ckpt import resolve_checkpoint
    args.draft_path = resolve_checkpoint(args.draft_path)
    ck = torch.load(args.draft_path, map_location="cpu")
    sd = ck.get("state_dict", ck)
    missing, unexpected = draft.load_state_dict(sd, strict=False)
    print(f"draft loaded: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    assert len(missing) == 0, missing[:5]

    files = sorted(glob.glob(os.path.join(args.data_dir, "*.pt")))[args.skip_first:]
    files = files[:args.num_clips]
    print(f"eval clips: {len(files)} rollout={args.rollout_length}", flush=True)

    K = args.rollout_length
    tot_anchor, tot_accept, full_chain = 0, 0, 0
    tot_anchor2, tot_accept2, full2 = 0, 0, 0
    step_match = torch.zeros(K)
    step_count = torch.zeros(K)

    with torch.no_grad():
        for fi, f in enumerate(files):
            d = torch.load(f, map_location="cpu")
            vis = d.get("vision_embeded")
            if vis is None:
                continue
            vis = vis.to(dev, DT).unsqueeze(0)
            for r in d["rounds"]:
                ctx1 = r["context_ids"].to(dev)
                out = r["output_ids"].to(dev)
                if int(out[0]) == BOS:
                    out = out[1:]
                if out.shape[0] < 3:
                    continue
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
                ctx_emb = torch.cat(pieces, dim=1)
                inp = torch.cat([ctx_emb, embed(out.unsqueeze(0))], dim=1)
                draft_ids = torch.cat(id_pieces + [out]).unsqueeze(0)
                T = draft_ids.shape[1]
                P = ctx_emb.shape[1]
                Lout = out.shape[0]
                to = lm(inputs_embeds=inp, output_hidden_states=True,
                        use_cache=False, return_dict=True)
                target_hiddens = [to.hidden_states[i + 1].to(DDT) for i in tlids]
                target_logits = to.logits.to(DDT)
                del to
                pos = torch.arange(T, device=dev).unsqueeze(0)
                loss_mask = (((pos + 1) >= P) & ((pos + 1) < P + Lout)).long()

                fused = torch.cat(target_hiddens, dim=-1).to(DDT)
                hidden_states = draft.fc(fused)
                target = _shift_left(target_logits)
                ids = _shift_left(draft_ids)
                lmask = loss_mask.to(DDT)[..., None]
                attn_full = torch.ones((1, T), dtype=torch.bool, device=dev)
                attn_mask = draft._prepare_decoder_attention_mask(
                    attn_full, (1, T), DDT, dev, 0)
                base_pos = torch.arange(0, T, device=dev, dtype=torch.long).unsqueeze(0)
                cache_hidden = [[], []]
                matches = {}
                matches_fix = {}
                for k in range(K):
                    inputs_embeds = embed(ids).to(DDT)
                    hidden_out, cache_hidden = draft.midlayer(
                        input_emb=inputs_embeds, hidden_states=hidden_states,
                        cache_hidden=cache_hidden, attention_mask=attn_mask,
                        position_ids=base_pos)
                    mask_bool = lmask.squeeze(-1).bool()
                    idxs = mask_bool[0].nonzero(as_tuple=True)[0]
                    if idxs.numel() > 0:
                        hm = draft.norm(hidden_out)[0, idxs]
                        pred = lm_head(hm).argmax(-1)
                        gold = target[0, idxs].argmax(-1)
                        ok = (pred == gold).cpu()
                        for j, i0 in enumerate(idxs.cpu().tolist()):
                            matches.setdefault(i0 + k, []).append(bool(ok[j]))
                            matches_fix.setdefault(i0, []).append(bool(ok[j]))
                        step_match[k] += ok.float().sum()
                        step_count[k] += ok.numel()
                    hidden_states = hidden_out
                    if k != K - 1:
                        ids = _shift_left(ids)
                        target = _shift_left(target)
                        lmask = _shift_left(lmask)
                for a, seq in matches.items():
                    acc = 0
                    for m in seq:
                        if not m:
                            break
                        acc += 1
                    tot_anchor += 1
                    tot_accept += acc
                    if acc == len(seq):
                        full_chain += 1
                for a, seq in matches_fix.items():
                    acc = 0
                    for m in seq:
                        if not m:
                            break
                        acc += 1
                    tot_anchor2 += 1
                    tot_accept2 += acc
                    if acc == K:
                        full2 += 1
            if (fi + 1) % 10 == 0:
                print(f"[{fi+1}/{len(files)}] anchors={tot_anchor} "
                      f"mean_accept={tot_accept/max(tot_anchor,1):.3f}/{K}", flush=True)

    print("=" * 50)
    print(f"clips={len(files)} anchors={tot_anchor}")
    print(f"MEAN_ACCEPT {tot_accept/max(tot_anchor,1):.4f} / {K}")
    print(f"FULL_CHAIN_RATE {full_chain/max(tot_anchor,1):.4f}")
    print(f"MEAN_ACCEPT_FIX {tot_accept2/max(tot_anchor2,1):.4f} / {K}  (anchors={tot_anchor2}, chain grouped by index)")
    print(f"FULL_CHAIN_RATE_FIX {full2/max(tot_anchor2,1):.4f}")
    rates = (step_match / step_count.clamp(min=1)).tolist()
    print("STEP_MATCH " + " ".join(f"{r:.3f}" for r in rates))
    print("EVAL_DONE")

if __name__ == "__main__":
    main()
