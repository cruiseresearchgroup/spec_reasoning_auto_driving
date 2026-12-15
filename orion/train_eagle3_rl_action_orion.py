from __future__ import annotations

import argparse, copy, os, random, sys, time
from collections import deque

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = "/path/to/workspace"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/code/alpamayo15_repo/src_eagle")
from train_dflash_orion import OrionCoT, collate, BOS, DTYPES
from train_eagle3_orion import build_eagle3_draft_for_llava, _CastHead, IMG
from eagle3_draft import save_eagle3_ckpt
import train_dflash_rl_action_orion as D
from train_dflash_rl_action_orion import (WAYPOINT_ID, load_planner, splice_vision, build_rounds,
                                          planner_trajs, update_ref_model)

def draft_ids_for(ctx, out, vis_len, device):
    pieces, prev = [], 0
    for pos in (ctx == IMG).nonzero(as_tuple=True)[0].tolist():
        if pos > prev:
            pieces.append(ctx[prev:pos])
        pieces.append(torch.zeros(vis_len, dtype=torch.long, device=device))
        prev = pos + 1
    if prev < ctx.shape[0]:
        pieces.append(ctx[prev:])
    pieces.append(out)
    return torch.cat(pieces).unsqueeze(0)

def draft_chain_logits(draft, embed, lm_head, fcin_full, draft_ids, P, b, gamma, DDT, device):
    L = P + b
    committed = draft_ids[:, :L]
    anchor = draft_ids[:, L:L + 1]
    shifted = torch.cat([committed[:, 1:], anchor], dim=1)
    fc_input = draft.fc(fcin_full[:, :L, :])
    pos_ids = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0)
    virtual_pos = torch.tensor([[L - 1]], device=device, dtype=torch.long)

    input_emb = embed(shifted).to(DDT)
    attn_mask = draft._prepare_decoder_attention_mask(
        torch.ones((1, L), dtype=torch.bool, device=device), (1, L), DDT, device, 0)
    cache_hidden = [[], []]
    h0, cache_hidden = draft.midlayer(input_emb=input_emb, hidden_states=fc_input,
                                      cache_hidden=cache_hidden, attention_mask=attn_mask, position_ids=pos_ids)
    last_h = h0[:, -1:, :]
    logit_0 = lm_head(draft.norm(last_h)).squeeze(0).squeeze(0)
    chain_logits, chain_hidden = [logit_0], last_h
    next_input = logit_0.argmax(dim=-1).view(1, 1)
    chain_attn_mask = torch.zeros((1, 1, 1, L), dtype=DDT, device=device)
    for _ in range(1, gamma):
        e = embed(next_input).to(DDT)
        h, cache_hidden = draft.midlayer(input_emb=e, hidden_states=chain_hidden, cache_hidden=cache_hidden,
                                         attention_mask=chain_attn_mask, position_ids=virtual_pos)
        lg = lm_head(draft.norm(h)).squeeze(0).squeeze(0)
        chain_logits.append(lg)
        chain_hidden = h
        next_input = lg.argmax(dim=-1).view(1, 1)
    return torch.stack(chain_logits, dim=0)

def _chain_shim(draft, embed, lm_head, hs, tlids, P, b, anchor_tok, BS, mask_id, DT, DDT, device):
    fcin_full, draft_ids = hs
    assert int(draft_ids[0, P + b]) == int(anchor_tok)
    return draft_chain_logits(draft, embed, lm_head, fcin_full, draft_ids, P, b, BS - 1, DDT, device)

D.draft_block_logits = _chain_shim

def rl_step(d, lm, planner, draft, draft_ref, embed, lm_head, tlids, args, device, rng, DT, DDT):
    vis = d.get("vision_embeded")
    if vis is None:
        return None
    vis = vis.to(device, DT).unsqueeze(0)
    rounds = build_rounds(d, device)
    if not rounds:
        return None
    lm_model = lm.get_model()
    BS = args.block_size
    gamma = BS - 1
    g = torch.Generator(device=device); g.manual_seed(rng.randrange(0, 2**31 - 1))
    noise = None if args.planner_noise == "zero" else torch.randn((1, 1, planner.L), device=device, generator=g)

    rejection_info = []
    with torch.no_grad():
        for ri, rd in enumerate(rounds):
            ctx_emb = splice_vision(embed, rd["ctx"], vis, DT)
            rd["ctx_emb"], rd["P"] = ctx_emb, ctx_emb.shape[1]
            inp = torch.cat([ctx_emb, embed(rd["out"].unsqueeze(0)).to(DT)], dim=1)
            o = lm(inputs_embeds=inp, output_hidden_states=True, use_cache=False, return_dict=True)
            fcin = torch.cat([o.hidden_states[i + 1] for i in tlids], dim=-1).to(DDT)
            del o
            dids = draft_ids_for(rd["ctx"], rd["out"], vis.shape[1], device)
            assert dids.shape[1] == inp.shape[1], (dids.shape, inp.shape)
            rd["hs"] = (fcin, dids)
            rd["suffix_emb"] = embed(rd["suffix"].unsqueeze(0)).to(DT)
            rd["wp_in_suffix"] = int((rd["suffix"] == WAYPOINT_ID).nonzero()[-1])
            rd["traj_gt"] = planner_trajs(lm_model, planner, inp, rd["suffix_emb"], rd["wp_in_suffix"], noise)
            N = rd["out"].shape[0]
            for b in range(0, max(N - 1, 0)):
                gt_avail = min(gamma, N - b - 1)
                if gt_avail <= 0:
                    continue
                lg = D.draft_block_logits(draft, embed, lm_head, rd["hs"], tlids, rd["P"], b, int(rd["out"][b]),
                                          BS, args.mask_token_id, DT, DDT, device)
                mm = lg.argmax(-1)[:gt_avail] != rd["out"][b + 1:b + 1 + gt_avail]
                if bool(mm.any()):
                    rejection_info.append((ri, b, int(mm.nonzero().flatten()[0]), gt_avail))
    n_cand = sum(max(rd["out"].shape[0] - 1, 0) for rd in rounds)
    if not rejection_info:
        return None

    order = list(range(len(rounds)))
    rng.shuffle(order)
    outs, cumulative = [], 0
    for ri in order:
        cursor = 0
        for (rj, b, first_rej, gt_avail) in rejection_info:
            if rj != ri or b < cursor or cumulative >= args.multiblock_max_total:
                continue
            n_take = min(args.multiblock_N, gt_avail - first_rej, args.multiblock_max_total - cumulative)
            if n_take <= 0:
                continue
            bl = D.compute_block_loss(rd=rounds[ri], lm_model=lm_model, planner=planner, draft=draft, draft_ref=draft_ref,
                                      embed=embed, lm_head=lm_head, tlids=tlids, b=b,
                                      contam_pos=list(range(first_rej, first_rej + n_take)), args=args, device=device,
                                      DT=DT, DDT=DDT, noise=noise)
            outs.append(bl)
            cumulative += n_take
            cursor = b + first_rej + n_take
        if cumulative >= args.multiblock_max_total:
            break
    if not outs:
        return None
    avg = lambda key: sum(float(o[key]) for o in outs) / len(outs)
    res = {"total_loss": sum(o["total_loss"] for o in outs) / len(outs)}
    for key in ["rl_loss", "kl_loss", "mean_reward", "min_mse", "mean_mse", "r_traj_mean", "r_text_mean",
                "mean_accepted", "max_accepted", "gt_available", "mean_accept_rate", "n_rejected", "n_matched"]:
        res[key] = avg(key)
    res.update(n_blocks=len(outs), n_contaminated=cumulative, rej_list_size=len(rejection_info),
               n_candidates=n_cand, n_rounds=len(rounds))
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_draft_path", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--data_dir", default=f"{ROOT}/data/orion_target_outputs")
    ap.add_argument("--exclude_list", default=f"{ROOT}/data/orion_splits/heldout_all.txt")
    ap.add_argument("--orion_llm", default=f"{ROOT}/models/orion/orion_lm_merged_fp16")
    ap.add_argument("--planner_path", default=f"{ROOT}/models/orion/orion_planner.pt")
    ap.add_argument("--lm_dtype", default="fp16", choices=list(DTYPES))
    ap.add_argument("--draft_dtype", default="bf16", choices=list(DTYPES))
    ap.add_argument("--target_layer_ids", type=str, default=None, help="default: from the init ckpt (1,15,28)")
    ap.add_argument("--block_size", type=int, default=8, help="gamma + 1 (8 -> chain of 7 = SFT rollout)")
    ap.add_argument("--mask_token_id", type=int, default=0, help="unused by the chain draft (kept for the shared loss code)")
    ap.add_argument("--num_epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--k_samples", type=int, default=32)
    ap.add_argument("--k_chunk_size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--w_traj", type=float, default=1.0)
    ap.add_argument("--w_text", type=float, default=0.5)
    ap.add_argument("--traj_scale", type=float, default=1.0, help="multiplies -MSE (m^2) before weighting")
    ap.add_argument("--adv_norm", action="store_true", help="divide the GRPO advantage by the group std")
    ap.add_argument("--planner_noise", default="shared", choices=["shared", "zero"])
    ap.add_argument("--kl_weight", type=float, default=0.02)
    ap.add_argument("--anchor_source", default="ref", choices=["policy", "ref", "weighted_all"])
    ap.add_argument("--anchor_rejected_weight", type=float, default=0.05)
    ap.add_argument("--multiblock_N", type=int, default=5)
    ap.add_argument("--multiblock_max_total", type=int, default=20)
    ap.add_argument("--ref_update_interval", type=int, default=0)
    ap.add_argument("--ref_update_mode", default="replace", choices=["replace", "ema"])
    ap.add_argument("--ref_ema_alpha", type=float, default=0.9)
    ap.add_argument("--max_clips", type=int, default=None)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--log_interval", type=int, default=5)
    ap.add_argument("--save_interval", type=int, default=250)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed); rng = random.Random(args.seed)
    device = torch.device("cuda", 0)
    os.makedirs(args.output_dir, exist_ok=True)
    DT, DDT = DTYPES[args.lm_dtype], DTYPES[args.draft_dtype]

    print(f"loading ORION LLM from {args.orion_llm}", flush=True)
    from mmcv.utils.llava_llama import LlavaLlamaForCausalLM
    lm = LlavaLlamaForCausalLM.from_pretrained(args.orion_llm, torch_dtype=DT).to(device).eval()
    for p in lm.parameters():
        p.requires_grad = False
    lcfg = lm.config
    embed = lm.get_model().embed_tokens
    lm_head = _CastHead(lm.lm_head, DT)
    assert embed.weight.shape[0] > WAYPOINT_ID, "LM has no <waypoint_ego> row — use the merged ORION LM"
    planner = load_planner(args.planner_path, device)
    print(f"LM dtype={DT} vocab={lcfg.vocab_size} planner params={sum(p.numel() for p in planner.parameters())/1e6:.0f}M", flush=True)


    import os as _os, sys as _sys

    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

    from hf_ckpt import resolve_checkpoint

    args.init_draft_path = resolve_checkpoint(args.init_draft_path)

    ck = torch.load(args.init_draft_path, map_location="cpu")
    sd = ck.get("state_dict", ck)
    tlids = [int(x) for x in args.target_layer_ids.split(",")] if args.target_layer_ids else \
        [int(x) for x in ck.get("target_layer_ids", [1, 15, 28])]
    rollout = int(ck.get("rollout_length", 7))
    draft = build_eagle3_draft_for_llava(lcfg, tlids, rollout, dtype=DDT).to(device)
    missing, unexpected = draft.load_state_dict(sd, strict=False)
    assert not missing, f"draft init missing keys: {missing[:5]}"
    print(f"draft init {args.init_draft_path}: tlids={tlids} rollout={rollout} block_size={args.block_size} "
          f"(gamma={args.block_size - 1}) missing=0 unexpected={len(unexpected)}", flush=True)
    draft.train()
    for p in draft.parameters():
        p.requires_grad = True
    draft_ref = copy.deepcopy(draft).eval()
    for p in draft_ref.parameters():
        p.requires_grad = False

    ds = OrionCoT(args.data_dir, args.max_clips, args.exclude_list)
    dl = DataLoader(ds, batch_size=1, shuffle=True, num_workers=2, collate_fn=collate)
    optim = torch.optim.AdamW(draft.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    global_step, accum, start_epoch, start_i = 0, 0, 0, -1
    if args.resume:
        rp = os.path.join(args.resume, "resume.pt") if os.path.isdir(args.resume) else args.resume
        if os.path.exists(rp):
            c = torch.load(rp, map_location=device)
            draft.load_state_dict(c["draft"]); optim.load_state_dict(c["optimizer"])
            global_step, start_epoch, start_i = c["global_step"], c["epoch"], c.get("step_in_epoch", -1)
            print(f"resumed global_step={global_step} epoch={start_epoch} step_in_epoch={start_i}", flush=True)
    print(f"train clips={len(ds)} K={args.k_samples} N={args.multiblock_N} max_total={args.multiblock_max_total} "
          f"lr={args.lr} kl={args.kl_weight} w=({args.w_traj},{args.w_text}) traj_scale={args.traj_scale} "
          f"noise={args.planner_noise} accum={args.grad_accum} draft=eagle3 gamma={args.block_size - 1}", flush=True)

    def save(step, epoch, i, rate):
        p = os.path.join(args.output_dir, f"draft_step_{step}.pt")
        save_eagle3_ckpt(draft, p)
        tmp = os.path.join(args.output_dir, "resume.pt.tmp")
        torch.save({"draft": draft.state_dict(), "optimizer": optim.state_dict(), "global_step": step,
                    "epoch": epoch, "step_in_epoch": i}, tmp)
        os.replace(tmp, os.path.join(args.output_dir, "resume.pt"))
        print(f"    -> saved draft_step_{step}.pt (rolling acc_rate={rate:.4f})", flush=True)

    t0 = time.time()
    rolling = deque(maxlen=max(1, args.save_interval // max(args.log_interval, 1)))
    skipped = seen = 0; rls = []
    done = False
    for epoch in range(start_epoch, args.num_epochs):
        for i, d in enumerate(dl):
            if epoch == start_epoch and i <= start_i:
                continue
            if args.max_steps and global_step >= args.max_steps:
                done = True; break
            try:
                out = rl_step(d, lm, planner, draft, draft_ref, embed, lm_head, tlids, args, device, rng, DT, DDT)
            except Exception as e:
                import traceback; print(f"  step err: {type(e).__name__}: {e}", flush=True); traceback.print_exc()
                continue
            seen += 1
            if out is None:
                skipped += 1
            else:
                rls.append(out["rej_list_size"])
                (out["total_loss"] / args.grad_accum).backward()
                accum += 1
                if accum % args.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(draft.parameters(), args.max_grad_norm)
                    optim.step(); optim.zero_grad()
            global_step += 1
            if (args.ref_update_interval > 0 and global_step % args.ref_update_interval == 0):
                update_ref_model(draft_ref, draft, args.ref_update_mode, args.ref_ema_alpha)
                print(f"  [ref_update] step={global_step} mode={args.ref_update_mode}", flush=True)
            if out is not None and global_step % args.log_interval == 0:
                rolling.append(out["mean_accept_rate"])
                rate = global_step / max(time.time() - t0, 1)
                print(f"  epoch {epoch+1} step {global_step} | rl={out['rl_loss']:+.4f} kl={out['kl_loss']:.4f} "
                      f"r_total={out['mean_reward']:+.4f} r_traj={out['r_traj_mean']:+.4f} r_text={out['r_text_mean']:.3f} "
                      f"mse_min={out['min_mse']:.4f} mse_mean={out['mean_mse']:.4f} "
                      f"acc_mean={out['mean_accepted']:.2f} acc_max={out['max_accepted']:.0f} gt_avail={out['gt_available']:.0f} "
                      f"acc_rate={out['mean_accept_rate']:.3f} skip%={100*skipped/max(seen,1):.1f} "
                      f"rej_n={sum(rls)/max(len(rls),1):.1f}/{out['n_candidates']} blocks={out['n_blocks']} "
                      f"contam={out['n_contaminated']} rounds={out['n_rounds']} | {rate:.2f} steps/s", flush=True)
                skipped = seen = 0; rls = []
            if global_step % args.save_interval == 0:
                save(global_step, epoch, i, sum(rolling) / max(len(rolling), 1))
        if done:
            break
    save_eagle3_ckpt(draft, os.path.join(args.output_dir, "draft_final.pt"))
    print(f"ORION_EAGLE_AARL_DONE global_step={global_step}", flush=True)

if __name__ == "__main__":
    main()
