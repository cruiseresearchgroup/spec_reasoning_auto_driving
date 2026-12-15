import argparse, glob, math, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist

ROOT = "/path/to/workspace"
sys.path.insert(0, f"{ROOT}/code/alpamayo15_repo/scripts/python/training")
from dflash_draft_llama import build_dflash_llama_draft, build_target_layer_ids

def is_main(rank): return rank == 0

BOS = 1
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}

class OrionCoT(Dataset):
    def __init__(self, out_dir, max_samples=None, exclude_list=None):
        self.files = sorted(glob.glob(os.path.join(out_dir, "*.pt")))
        if exclude_list:
            ex = set(l.strip() for l in open(exclude_list) if l.strip())
            n0 = len(self.files)
            self.files = [f for f in self.files if os.path.basename(f) not in ex]
            print(f"exclude_list: {len(ex)} listed, {n0 - len(self.files)} removed, {len(self.files)} kept", flush=True)
        if max_samples:
            self.files = self.files[:max_samples]

    def __len__(self): return len(self.files)

    def __getitem__(self, i):
        d = torch.load(self.files[i], map_location="cpu")
        return d

def collate(batch): return batch[0]

def pos_weights(block_size, device):
    return torch.tensor([math.exp(-k / block_size) for k in range(block_size)],
                        device=device)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--data_dir", default=f"{ROOT}/data/orion_target_outputs")
    ap.add_argument("--orion_llm", default=f"{ROOT}/models/orion/orion_lm_merged_fp16")
    ap.add_argument("--lm_dtype", default="fp16", choices=list(DTYPES))
    ap.add_argument("--draft_dtype", default="bf16", choices=list(DTYPES))
    ap.add_argument("--exclude_list", default=None, help="file of basenames to hold out")
    ap.add_argument("--num_draft_layers", type=int, default=4)
    ap.add_argument("--block_size", type=int, default=16)
    ap.add_argument("--num_target_features", type=int, default=5)
    ap.add_argument("--mask_token_id", type=int, default=0)
    ap.add_argument("--num_epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--save_interval", type=int, default=1000)
    ap.add_argument("--log_interval", type=int, default=20)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--init", type=str, default=None)
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)
    os.makedirs(args.out_dir, exist_ok=True)

    if is_main(rank):
        print(f"loading ORION LLM from {args.orion_llm}", flush=True)
    from mmcv.utils.llava_llama import LlavaLlamaForCausalLM
    DT, DDT = DTYPES[args.lm_dtype], DTYPES[args.draft_dtype]
    lm = LlavaLlamaForCausalLM.from_pretrained(
        args.orion_llm, torch_dtype=DT).to(dev).eval()
    for p in lm.parameters():
        p.requires_grad = False
    lcfg = lm.config
    if is_main(rank):
        print(f"LM dtype={DT} vocab={lcfg.vocab_size} embed_rows={lm.get_model().embed_tokens.weight.shape[0]} "
              f"draft dtype={DDT}", flush=True)
    embed = lm.get_model().embed_tokens
    lm_head = lm.lm_head
    tlids = build_target_layer_ids(lcfg.num_hidden_layers, args.num_target_features)

    draft = build_dflash_llama_draft(
        lcfg, num_draft_layers=args.num_draft_layers, block_size=args.block_size,
        mask_token_id=args.mask_token_id, num_target_features=args.num_target_features,
        target_layer_ids=tlids, dtype=DDT).to(dev)
    if args.init:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from hf_ckpt import resolve_checkpoint
        args.init = resolve_checkpoint(args.init)
    if args.init and os.path.exists(args.init):
        draft.load_state_dict(torch.load(args.init, map_location=dev)["state_dict"], strict=False)
    draft.train()
    if world > 1:
        draft = nn.parallel.DistributedDataParallel(draft, device_ids=[local_rank],
                                                    find_unused_parameters=True)
    core = draft.module if hasattr(draft, "module") else draft

    ds = OrionCoT(args.data_dir, args.max_samples, args.exclude_list)
    samp = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True) if world > 1 else None
    dl = DataLoader(ds, batch_size=1, sampler=samp, shuffle=(samp is None),
                    num_workers=2, collate_fn=collate)
    opt = torch.optim.AdamW([p for p in core.parameters() if p.requires_grad], lr=args.lr)
    BS = args.block_size
    W = pos_weights(BS, dev)

    gstep = 0
    if args.resume and os.path.exists(os.path.join(args.resume, "resume.pt")):
        ck = torch.load(os.path.join(args.resume, "resume.pt"), map_location=dev)
        core.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"]); gstep = ck["gstep"]
        if is_main(rank): print(f"resumed gstep={gstep}", flush=True)

    if is_main(rank):
        print(f"data={len(ds)} draft_params={sum(p.numel() for p in core.parameters())/1e6:.1f}M "
              f"tlids={tlids}", flush=True)

    for epoch in range(args.num_epochs):
        if samp: samp.set_epoch(epoch)
        for d in dl:
            vis = d["vision_embeded"]
            if vis is None:
                continue
            vis = vis.to(dev, DT).unsqueeze(0)
            step_loss, nblk = 0.0, 0
            opt.zero_grad()
            IMG = -200
            for r in d["rounds"]:
                ctx1 = r["context_ids"].to(dev)
                out = r["output_ids"].to(dev).unsqueeze(0)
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
                with torch.no_grad():
                    to = lm(inputs_embeds=inp, output_hidden_states=True,
                            use_cache=False, return_dict=True)
                hs = to.hidden_states
                P = ctx_emb.shape[1]
                Lout = out.shape[1]
                starts = list(range(0, Lout - 1, BS))
                for s in starts:
                    e = min(s + BS, Lout)
                    blen = e - s
                    if blen < 2:
                        continue
                    ctx_lo, ctx_hi = P + 0, P + s + 1
                    tgt = torch.stack([hs[i][:, ctx_lo - 1:ctx_hi, :] for i in tlids], dim=-1)
                    tgt = tgt.reshape(1, ctx_hi - (ctx_lo - 1), -1).to(DDT)
                    ctx_pos = torch.arange(ctx_lo - 1, ctx_hi, device=dev).unsqueeze(0)
                    blk = torch.full((1, BS), args.mask_token_id, dtype=torch.long, device=dev)
                    blk[0, 0] = out[0, s]
                    noise = embed(blk).to(DDT)
                    q_pos = torch.arange(P + s, P + s + BS, device=dev).unsqueeze(0)
                    h = core(noise_embedding=noise, target_hidden=tgt,
                             q_position_ids=q_pos, ctx_position_ids=ctx_pos)
                    logits = lm_head(h[:, :BS - 1, :].to(DT)).float()
                    labels = torch.full((BS - 1,), -100, dtype=torch.long, device=dev)
                    nlab = min(BS - 1, blen - 1)
                    labels[:nlab] = out[0, s + 1:s + 1 + nlab]
                    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels,
                                         ignore_index=-100, reduction="none")
                    wl = (ce * W[:BS - 1]).sum() / (W[:nlab].sum() + 1e-6)
                    wl.backward()
                    step_loss += wl.item(); nblk += 1
            if nblk == 0:
                continue
            torch.nn.utils.clip_grad_norm_([p for p in core.parameters() if p.requires_grad], 1.0)
            opt.step()
            gstep += 1
            if is_main(rank) and gstep % args.log_interval == 0:
                print(f"epoch {epoch+1} gstep {gstep} loss {step_loss/nblk:.4f} nblk {nblk}", flush=True)
            if is_main(rank) and gstep % args.save_interval == 0:
                torch.save({"state_dict": core.state_dict(), "num_draft_layers": args.num_draft_layers,
                            "block_size": BS, "mask_token_id": args.mask_token_id},
                           os.path.join(args.out_dir, f"draft_step_{gstep}.pt"))
                torch.save({"state_dict": core.state_dict(), "opt": opt.state_dict(), "gstep": gstep},
                           os.path.join(args.out_dir, "resume.pt"))
    if is_main(rank):
        torch.save({"state_dict": core.state_dict(), "num_draft_layers": args.num_draft_layers,
                    "block_size": BS, "mask_token_id": args.mask_token_id},
                   os.path.join(args.out_dir, "draft_final.pt"))
        print(f"ORION_TRAIN_DONE gstep={gstep}", flush=True)

if __name__ == "__main__":
    main()
