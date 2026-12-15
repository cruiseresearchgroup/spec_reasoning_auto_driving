import argparse, glob, os, sys
import torch

ROOT = "/path/to/workspace"
sys.path.insert(0, f"{ROOT}/code/alpamayo15_repo/scripts/python/training")
from dflash_draft_llama import build_dflash_llama_draft, build_target_layer_ids
from train_dflash_orion import BOS, DTYPES

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft_path", required=True)
    ap.add_argument("--data_dir", default=f"{ROOT}/data/orion_target_outputs")
    ap.add_argument("--orion_llm", default=f"{ROOT}/models/orion/orion_lm_merged_fp16")
    ap.add_argument("--lm_dtype", default="fp16", choices=list(DTYPES))
    ap.add_argument("--draft_dtype", default="bf16", choices=list(DTYPES))
    ap.add_argument("--num_draft_layers", type=int, default=4)
    ap.add_argument("--block_size", type=int, default=16)
    ap.add_argument("--num_target_features", type=int, default=5)
    ap.add_argument("--mask_token_id", type=int, default=0)
    ap.add_argument("--num_clips", type=int, default=100)
    ap.add_argument("--skip_first", type=int, default=17000,
                    help="eval on files after this index (held-out tail)")
    ap.add_argument("--shard", action="store_true", help="device_map shard target")
    ap.add_argument("--gpu0_max_mem", type=str, default="6GiB")
    args = ap.parse_args()

    dev = torch.device("cuda", 0)
    DT, DDT = DTYPES[args.lm_dtype], DTYPES[args.draft_dtype]
    from mmcv.utils.llava_llama import LlavaLlamaForCausalLM
    if args.shard:
        ngpu = torch.cuda.device_count()
        max_mem = {i: ("20GiB" if i else args.gpu0_max_mem) for i in range(ngpu)}
        lm = LlavaLlamaForCausalLM.from_pretrained(
            args.orion_llm, torch_dtype=DT,
            device_map="auto", max_memory=max_mem).eval()
    else:
        lm = LlavaLlamaForCausalLM.from_pretrained(
            args.orion_llm, torch_dtype=DT).to(dev).eval()
    for p in lm.parameters():
        p.requires_grad = False
    lcfg = lm.config
    embed = lm.get_model().embed_tokens
    lm_head = lm.lm_head
    emb_dev = embed.weight.device
    head_dev = lm_head.weight.device
    tlids = build_target_layer_ids(lcfg.num_hidden_layers, args.num_target_features)

    core = build_dflash_llama_draft(
        lcfg, num_draft_layers=args.num_draft_layers, block_size=args.block_size,
        mask_token_id=args.mask_token_id, num_target_features=args.num_target_features,
        target_layer_ids=tlids, dtype=DDT).to(dev).eval()
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from hf_ckpt import resolve_checkpoint
    args.draft_path = resolve_checkpoint(args.draft_path)
    ck = torch.load(args.draft_path, map_location="cpu")
    sd = ck.get("state_dict", ck)
    missing, unexpected = core.load_state_dict(sd, strict=False)
    print(f"draft loaded: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    assert len(missing) == 0, f"missing keys: {missing[:5]}"

    files = sorted(glob.glob(os.path.join(args.data_dir, "*.pt")))[args.skip_first:]
    files = files[:args.num_clips]
    print(f"eval clips: {len(files)} (tail after {args.skip_first}) BS={args.block_size}", flush=True)

    BS = args.block_size
    IMG = -200
    tot_blocks, tot_accept, full_blocks = 0, 0, 0
    pos_match = torch.zeros(BS - 1)
    pos_count = torch.zeros(BS - 1)

    with torch.no_grad():
        for fi, f in enumerate(files):
            d = torch.load(f, map_location="cpu")
            vis = d.get("vision_embeded")
            if vis is None:
                continue
            vis = vis.to(emb_dev, DT).unsqueeze(0)
            for r in d["rounds"]:
                ctx1 = r["context_ids"].to(emb_dev)
                out = r["output_ids"].to(emb_dev).unsqueeze(0)
                if int(out[0, 0]) == BOS:
                    out = out[:, 1:]
                if out.shape[1] < 2:
                    continue
                pieces, prev = [], 0
                for pos in (ctx1 == IMG).nonzero(as_tuple=True)[0].tolist():
                    if pos > prev:
                        pieces.append(embed(ctx1[prev:pos].unsqueeze(0)))
                    pieces.append(vis)
                    prev = pos + 1
                if prev < ctx1.shape[0]:
                    pieces.append(embed(ctx1[prev:].unsqueeze(0)))
                ctx_emb = torch.cat(pieces, dim=1)
                inp = torch.cat([ctx_emb, embed(out)], dim=1)
                to = lm(inputs_embeds=inp, output_hidden_states=True,
                        use_cache=False, return_dict=True)
                hs = to.hidden_states
                P = ctx_emb.shape[1]
                Lout = out.shape[1]
                for s in range(0, Lout - 1, BS):
                    blen = min(s + BS, Lout) - s
                    if blen < 2:
                        continue
                    ctx_lo, ctx_hi = P, P + s + 1
                    tgt = torch.stack(
                        [hs[i][:, ctx_lo - 1:ctx_hi, :].to(dev, DDT) for i in tlids], dim=-1)
                    tgt = tgt.reshape(1, ctx_hi - (ctx_lo - 1), -1)
                    ctx_pos = torch.arange(ctx_lo - 1, ctx_hi, device=dev).unsqueeze(0)
                    blk = torch.full((1, BS), args.mask_token_id, dtype=torch.long, device=emb_dev)
                    blk[0, 0] = out[0, s]
                    noise = embed(blk).to(dev, DDT)
                    q_pos = torch.arange(P + s, P + s + BS, device=dev).unsqueeze(0)
                    h = core(noise_embedding=noise, target_hidden=tgt,
                             q_position_ids=q_pos, ctx_position_ids=ctx_pos)
                    logits = lm_head(h[:, :BS - 1, :].to(head_dev, DT))
                    pred = logits.argmax(-1)[0].cpu()
                    nlab = min(BS - 1, blen - 1)
                    gold = out[0, s + 1:s + 1 + nlab].cpu()
                    match = (pred[:nlab] == gold)
                    acc = 0
                    for m in match.tolist():
                        if not m:
                            break
                        acc += 1
                    tot_blocks += 1
                    tot_accept += acc
                    if acc == nlab:
                        full_blocks += 1
                    pos_match[:nlab] += match.float()
                    pos_count[:nlab] += 1
            if (fi + 1) % 10 == 0:
                print(f"[{fi+1}/{len(files)}] blocks={tot_blocks} "
                      f"mean_accept={tot_accept/max(tot_blocks,1):.3f}/{BS-1}", flush=True)

    print("=" * 50)
    print(f"clips={len(files)} blocks={tot_blocks}")
    print(f"MEAN_ACCEPT {tot_accept/max(tot_blocks,1):.4f} / {BS-1}")
    print(f"FULL_BLOCK_RATE {full_blocks/max(tot_blocks,1):.4f}")
    rates = (pos_match / pos_count.clamp(min=1)).tolist()
    print("POS_MATCH " + " ".join(f"{r:.3f}" for r in rates))
    print("EVAL_DONE")

if __name__ == "__main__":
    main()
