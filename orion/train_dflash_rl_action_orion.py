from __future__ import annotations

import argparse, copy, json, math, os, random, sys, time
from collections import deque
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = "/path/to/workspace"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dflash_draft_llama import build_dflash_llama_draft, build_target_layer_ids
from train_dflash_orion import OrionCoT, collate, BOS, DTYPES

IMG = -200
WAYPOINT_ID = 32000
PLAN_IDS = [1, 29871, 3148, 1001, 29901, 3529, 3867, 278, 18987, 23324, 706, 363, 278, 321, 1484,
            1559, 1728, 9590, 29889, 319, 1799, 9047, 13566, 29901, 2266, 338, 278, 18987, 23324,
            706, WAYPOINT_ID, 2]
assert PLAN_IDS[-2] == WAYPOINT_ID

class _PresentDistribution(nn.Module):
    def __init__(self, hidden=4096, latent=32):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.conv1 = nn.Conv1d(hidden, hidden * 2, 1)
        self.encoder.conv2 = nn.Conv1d(hidden * 2, hidden * 2, 1)
        self.encoder.conv3 = nn.Conv1d(hidden * 2, hidden // 2, 1)
        self.last_conv = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(hidden // 2, 2 * latent, 1))
        self.latent = latent

    def forward(self, s_t, min_ls, max_ls):
        x = s_t.permute(0, 2, 1).float()
        x = F.relu(self.encoder.conv1(x)); x = F.relu(self.encoder.conv2(x)); x = self.encoder.conv3(x)
        mls = self.last_conv(x).permute(0, 2, 1)
        mu, ls = mls[..., :self.latent], mls[..., self.latent:]
        return mu, torch.clamp(ls, min_ls, max_ls)

class _PredictModel(nn.Module):
    def __init__(self, latent=32, hidden_ch=1024, out=4096, layers=4):
        super().__init__()
        self.gru = nn.GRU(input_size=latent, hidden_size=hidden_ch, num_layers=layers)
        self.linear1 = nn.Linear(hidden_ch, hidden_ch * 2)
        self.linear2 = nn.Linear(hidden_ch * 2, hidden_ch * 4)
        self.linear3 = nn.Linear(hidden_ch * 4, out)

    def forward(self, x, h):
        x, _ = self.gru(x, h)
        x = F.relu(self.linear1(x)); x = F.relu(self.linear2(x))
        return self.linear3(x)

class OrionPlanner(nn.Module):

    def __init__(self, meta):
        super().__init__()
        H, L, LD, T, M = meta["hidden"], meta["latent_dim"], meta["layer_dim"], meta["fut_ts"], meta["ego_fut_mode"]
        self.H, self.L, self.LD, self.T, self.M = H, L, LD, T, M
        self.min_ls, self.max_ls, self.with_cur = meta["min_log_sigma"], meta["max_log_sigma"], meta["with_cur"]
        self.present_distribution = _PresentDistribution(H, L)
        self.predict_model = _PredictModel(L, H // LD, H, LD)
        dec_in = 2 * H if self.with_cur else H
        self.ego_fut_decoder = nn.Sequential(nn.Linear(dec_in, 8192), nn.ReLU(), nn.Linear(8192, 8192), nn.ReLU(),
                                             nn.Linear(8192, M * 2))

    @torch.no_grad()
    def forward(self, ego_feature, noise=None):
        B = ego_feature.shape[0]
        cur = ego_feature.float().unsqueeze(1)
        mu, ls = self.present_distribution(cur, self.min_ls, self.max_ls)
        if noise is None:
            noise = torch.zeros_like(mu)
        sample = mu + torch.exp(ls) * noise.to(mu)
        fpi = sample.permute(1, 0, 2).expand(self.T, B, self.L).contiguous()
        h0 = ego_feature.float().view(B, self.LD, self.H // self.LD).permute(1, 0, 2).contiguous()
        fut = self.predict_model(fpi, h0)
        if self.with_cur:
            states = torch.cat([cur.permute(1, 0, 2).expand(self.T, B, self.H), fut], dim=-1)
        else:
            states = fut
        out = self.ego_fut_decoder(states)
        return out.view(self.T, B, self.M, 2).permute(1, 2, 0, 3).contiguous()

def load_planner(path, device):
    ck = torch.load(path, map_location="cpu")
    pl = OrionPlanner(ck["meta"])
    missing, unexpected = pl.load_state_dict(ck["state_dict"], strict=True), None
    return pl.to(device).eval()

def splice_vision(embed, ids, vis, DT):
    pieces, prev = [], 0
    for pos in (ids == IMG).nonzero(as_tuple=True)[0].tolist():
        if pos > prev:
            pieces.append(embed(ids[prev:pos].unsqueeze(0)))
        pieces.append(vis)
        prev = pos + 1
    if prev < ids.shape[0]:
        pieces.append(embed(ids[prev:].unsqueeze(0)))
    return torch.cat(pieces, dim=1).to(DT)

def build_rounds(d, device):
    R = d["rounds"]
    plan = torch.tensor(PLAN_IDS, dtype=torch.long, device=device)
    last = len(R) - 1
    rounds = []
    for k, r in enumerate(R):
        ctx = r["context_ids"].to(device)
        out_rec = r["output_ids"].to(device)
        out = out_rec[1:] if int(out_rec[0]) == BOS else out_rec
        if out.shape[0] < 2:
            continue
        if k < last:
            consumed = ctx.shape[0] + out_rec.shape[0]
            tail = R[last]["context_ids"].to(device)[consumed:]
            suffix = torch.cat([tail, R[last]["output_ids"].to(device), plan])
        else:
            suffix = plan
        rounds.append(dict(k=k, ctx=ctx, out=out, suffix=suffix))
    return rounds

def _expand_past(past, n):
    return tuple((k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1)) for k, v in past)

@torch.no_grad()
def planner_trajs(lm_model, planner, prefix_emb, suffix_embs, wp_offset, noise):
    B = suffix_embs.shape[0]
    o = lm_model(inputs_embeds=prefix_emb, use_cache=True, return_dict=True)
    past = _expand_past(o.past_key_values, B)
    o2 = lm_model(inputs_embeds=suffix_embs, past_key_values=past, use_cache=False, return_dict=True)
    ego = o2.last_hidden_state[:, wp_offset, :]
    pred = planner(ego, noise.expand(B, -1, -1) if noise is not None else None)
    return pred.cumsum(dim=2)

def draft_block_logits(draft, embed, lm_head, hs, tlids, P, b, anchor_tok, BS, mask_id, DT, DDT, device):
    tgt = torch.stack([hs[i][:, P - 1:P + b + 1, :] for i in tlids], dim=-1)
    tgt = tgt.reshape(1, b + 2, -1).to(DDT)
    ctx_pos = torch.arange(P - 1, P + b + 1, device=device).unsqueeze(0)
    blk = torch.full((1, BS), mask_id, dtype=torch.long, device=device)
    blk[0, 0] = anchor_tok
    noise = embed(blk).to(DDT)
    q_pos = torch.arange(P + b, P + b + BS, device=device).unsqueeze(0)
    h = draft(noise_embedding=noise, target_hidden=tgt, q_position_ids=q_pos, ctx_position_ids=ctx_pos)
    return lm_head(h[:, :BS - 1, :].to(DT)).float().squeeze(0)

@torch.no_grad()
def update_ref_model(ref, trainable, mode="replace", ema_alpha=0.9):
    if mode == "replace":
        ref.load_state_dict(trainable.state_dict(), strict=False)
    else:
        rs = dict(ref.named_parameters())
        for n, p in trainable.named_parameters():
            if n in rs:
                rs[n].data.mul_(ema_alpha).add_(p.data.to(rs[n].dtype), alpha=1.0 - ema_alpha)
    ref.eval()

def compute_block_loss(*, rd, lm_model, planner, draft, draft_ref, embed, lm_head, tlids,
                       b, contam_pos, args, device, DT, DDT, noise):
    out, P, hs = rd["out"], rd["P"], rd["hs"]
    N, BS, K = out.shape[0], args.block_size, args.k_samples
    anchor = int(out[b])
    logits = draft_block_logits(draft, embed, lm_head, hs, tlids, P, b, anchor, BS, args.mask_token_id, DT, DDT, device)
    with torch.no_grad():
        ref_logits = draft_block_logits(draft_ref, embed, lm_head, hs, tlids, P, b, anchor, BS, args.mask_token_id, DT, DDT, device)
    Bm1 = BS - 1
    gt_avail = min(Bm1, N - b - 1)
    greedy = logits.argmax(-1)
    gt_blk = out[b + 1:b + 1 + gt_avail]
    gm = greedy[:gt_avail] == gt_blk
    matched = torch.zeros(Bm1, dtype=torch.bool, device=device); matched[:gt_avail] = gm
    rejected = torch.zeros(Bm1, dtype=torch.bool, device=device); rejected[:gt_avail] = ~gm
    R = int(rejected.sum())
    contam_pos = [int(p) for p in contam_pos if 0 <= int(p) < gt_avail]
    contam = torch.zeros(Bm1, dtype=torch.bool, device=device)
    if contam_pos:
        contam[torch.tensor(contam_pos, device=device)] = True
    stochastic = contam & rejected

    sampled = greedy.unsqueeze(1).expand(-1, K).clone()
    n_stoch = int(stochastic.sum())
    if n_stoch > 0:
        probs = F.softmax(logits[stochastic] / args.temperature, dim=-1)
        sampled[stochastic] = torch.multinomial(probs, K, replacement=True)
    logp = F.log_softmax(logits, dim=-1)
    logp_s = torch.gather(logp.unsqueeze(1).expand(-1, K, -1), -1, sampled.unsqueeze(-1)).squeeze(-1)
    seq_logp = (logp_s * stochastic.unsqueeze(1).float()).sum(0)
    matches_pre = sampled[:gt_avail] == gt_blk.unsqueeze(1)

    first = b + 1 + min(contam_pos) if contam_pos else N
    mixed = out.unsqueeze(0).repeat(K, 1)
    for p in contam_pos:
        mixed[:, b + 1 + p] = sampled[p]
    with torch.no_grad():
        prefix_emb = torch.cat([rd["ctx_emb"], embed(out[:first].unsqueeze(0)).to(DT)], dim=1)
        suf_fixed = rd["suffix_emb"]
        wp_offset = (N - first) + rd["wp_in_suffix"]
        trajs = []
        for s in range(0, K, max(1, args.k_chunk_size)):
            e = min(s + args.k_chunk_size, K)
            tail_emb = embed(mixed[s:e, first:]).to(DT)
            suf = torch.cat([tail_emb, suf_fixed.expand(e - s, -1, -1)], dim=1)
            trajs.append(planner_trajs(lm_model, planner, prefix_emb, suf, wp_offset, noise))
        traj_mix = torch.cat(trajs, 0)
    diff = traj_mix - rd["traj_gt"]
    mse = (diff * diff).mean(dim=(1, 2, 3))
    r_traj = -mse * args.traj_scale
    if contam_pos:
        ct = torch.tensor(contam_pos, device=device)
        r_text = (sampled[ct] == out[b + 1 + ct].unsqueeze(1)).float().mean(0)
    else:
        r_text = torch.zeros(K, device=device)
    rewards = args.w_traj * r_traj + args.w_text * r_text
    adv = rewards - rewards.mean()
    if args.adv_norm:
        adv = adv / (rewards.std() + 1e-6)
    rl_loss = -(adv.detach() * seq_logp).mean()

    with torch.no_grad():
        log_ref = F.log_softmax(ref_logits, -1)
        ref_greedy = ref_logits.argmax(-1)
    log_pi = F.log_softmax(logits, -1)
    kl_pos = (log_pi.exp() * (log_pi - log_ref)).sum(-1)
    ref_m = torch.zeros(Bm1, dtype=torch.bool, device=device); ref_m[:gt_avail] = ref_greedy[:gt_avail] == gt_blk
    if args.anchor_source == "policy":
        w = matched.float()
    elif args.anchor_source == "ref":
        w = ref_m.float()
    else:
        w = torch.full_like(kl_pos, args.anchor_rejected_weight); w[ref_m] = 1.0
        w[gt_avail:] = 0.0
    kl_loss = (kl_pos * w).sum() / w.sum() if w.sum() > 0 else torch.zeros((), device=device)
    total = rl_loss + args.kl_weight * kl_loss
    acc_len = matches_pre.long().cumprod(0).sum(0).float()
    return {
        "total_loss": total, "rl_loss": rl_loss.detach(), "kl_loss": kl_loss.detach(),
        "mean_reward": rewards.mean().detach(), "min_mse": mse.min().detach(), "mean_mse": mse.mean().detach(),
        "r_traj_mean": r_traj.mean().detach(), "r_text_mean": r_text.mean().detach(),
        "mean_accepted": acc_len.mean().detach(), "max_accepted": acc_len.max().detach(),
        "gt_available": float(gt_avail), "mean_accept_rate": (acc_len / max(gt_avail, 1)).mean().detach(),
        "n_rejected": float(R), "n_matched": float((w > 0).sum()), "n_stoch": n_stoch,
        "block_start": b, "round": rd["k"],
    }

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
    g = torch.Generator(device=device); g.manual_seed(rng.randrange(0, 2**31 - 1))
    noise = None if args.planner_noise == "zero" else torch.randn((1, 1, planner.L), device=device, generator=g)

    rejection_info = []
    with torch.no_grad():
        for ri, rd in enumerate(rounds):
            ctx_emb = splice_vision(embed, rd["ctx"], vis, DT)
            rd["ctx_emb"], rd["P"] = ctx_emb, ctx_emb.shape[1]
            inp = torch.cat([ctx_emb, embed(rd["out"].unsqueeze(0)).to(DT)], dim=1)
            rd["hs"] = lm(inputs_embeds=inp, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
            rd["suffix_emb"] = embed(rd["suffix"].unsqueeze(0)).to(DT)
            rd["wp_in_suffix"] = int((rd["suffix"] == WAYPOINT_ID).nonzero()[-1])
            rd["traj_gt"] = planner_trajs(lm_model, planner, inp, rd["suffix_emb"], rd["wp_in_suffix"], noise)
            N = rd["out"].shape[0]
            for b in range(0, max(N - 1, 0)):
                gt_avail = min(BS - 1, N - b - 1)
                if gt_avail <= 0:
                    continue
                lg = draft_block_logits(draft, embed, lm_head, rd["hs"], tlids, rd["P"], b, int(rd["out"][b]),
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
            bl = compute_block_loss(rd=rounds[ri], lm_model=lm_model, planner=planner, draft=draft, draft_ref=draft_ref,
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
    ap.add_argument("--num_draft_layers", type=int, default=4)
    ap.add_argument("--block_size", type=int, default=16)
    ap.add_argument("--num_target_features", type=int, default=5)
    ap.add_argument("--mask_token_id", type=int, default=0)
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
    ap.add_argument("--traj_reward_mode", default="all", choices=["all"], help="cmd mode reserved (no cmd table)")
    ap.add_argument("--adv_norm", action="store_true", help="divide the GRPO advantage by the group std")
    ap.add_argument("--planner_noise", default="shared", choices=["shared", "zero"],
                    help="VAE latent noise: one seeded draw per clip shared by GT and all rollouts, or the mean")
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
    embed, lm_head = lm.get_model().embed_tokens, lm.lm_head
    assert embed.weight.shape[0] > WAYPOINT_ID, "LM has no <waypoint_ego> row — use the merged ORION LM"
    planner = load_planner(args.planner_path, device)
    print(f"LM dtype={DT} vocab={lcfg.vocab_size} planner params={sum(p.numel() for p in planner.parameters())/1e6:.0f}M", flush=True)


    import os as _os, sys as _sys

    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

    from hf_ckpt import resolve_checkpoint

    args.init_draft_path = resolve_checkpoint(args.init_draft_path)

    ck = torch.load(args.init_draft_path, map_location="cpu")
    sd = ck.get("state_dict", ck)
    num_layers = int(ck.get("num_draft_layers") or args.num_draft_layers)
    BS = int(ck.get("block_size") or args.block_size)
    mask_id = int(ck.get("mask_token_id", args.mask_token_id))
    args.block_size, args.mask_token_id = BS, mask_id
    tlids = build_target_layer_ids(lcfg.num_hidden_layers, args.num_target_features)
    draft = build_dflash_llama_draft(lcfg, num_draft_layers=num_layers, block_size=BS, mask_token_id=mask_id,
                                     num_target_features=args.num_target_features, target_layer_ids=tlids, dtype=DDT).to(device)
    missing, unexpected = draft.load_state_dict(sd, strict=False)
    assert not missing, f"draft init missing keys: {missing[:5]}"
    print(f"draft init {args.init_draft_path}: L={num_layers} BS={BS} mask={mask_id} tlids={tlids} unexpected={len(unexpected)}", flush=True)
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
          f"noise={args.planner_noise} accum={args.grad_accum}", flush=True)

    def save(step, epoch, i, rate):
        torch.save({"state_dict": draft.state_dict(), "num_draft_layers": num_layers, "block_size": BS,
                    "mask_token_id": mask_id, "rolling_acc_rate": float(rate)},
                   os.path.join(args.output_dir, f"draft_step_{step}.pt"))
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
    torch.save({"state_dict": draft.state_dict(), "num_draft_layers": num_layers, "block_size": BS,
                "mask_token_id": mask_id}, os.path.join(args.output_dir, "draft_final.pt"))
    print(f"ORION_AARL_DONE global_step={global_step}", flush=True)

if __name__ == "__main__":
    main()
