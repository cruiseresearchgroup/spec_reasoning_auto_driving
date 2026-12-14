from __future__ import annotations

import argparse, glob, json, math, os, random, sys, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from alpamayo_r1.models.dflash_draft_cosmos3 import (
    build_draft, get_cosmos3_embed_and_head, get_target_3d_position_ids_cosmos3,
    MASK_ID, PAD_ID, IMAGE_PAD_ID)
from dflash.model import build_target_layer_ids, extract_context_feature

class A2ETargetOutputDataset(Dataset):
    def __init__(self, out_dir, include_uuids=None, exclude_uuids=None, max_samples=None, min_gen=1):
        files = sorted(glob.glob(os.path.join(out_dir, "*.pt")))
        if include_uuids is not None:
            s = set(include_uuids); files = [f for f in files if Path(f).stem in s]
        if exclude_uuids is not None:
            s = set(exclude_uuids); files = [f for f in files if Path(f).stem not in s]
        if max_samples: files = files[:max_samples]
        self.files = files; self.min_gen = min_gen

    def __len__(self): return len(self.files)

    def __getitem__(self, i):
        d = torch.load(self.files[i], weights_only=False, mmap=False)
        p = d["prompt_input_ids"].reshape(-1); o = d["output_token_ids"].reshape(-1)
        return {
            "input_ids": torch.cat([p, o]), "prompt_len": int(p.numel()), "num_generated": int(o.numel()),
            "pixel_values": d["pixel_values"], "image_grid_thw": d["image_grid_thw"].reshape(-1, 3),
            "mm_token_type_ids": d["mm_token_type_ids"].reshape(-1).long(), "clip_id": d["clip_id"],
        }

def collate(feats):
    B = len(feats); lens = [f["input_ids"].numel() for f in feats]; L = max(lens)
    ids = torch.full((B, L), PAD_ID, dtype=torch.long); am = torch.zeros((B, L), dtype=torch.long)
    tt = torch.zeros((B, L), dtype=torch.long)
    for i, f in enumerate(feats):
        n = lens[i]; ids[i, :n] = f["input_ids"]; am[i, :n] = 1
        tt[i, :f["mm_token_type_ids"].numel()] = f["mm_token_type_ids"]
    return {
        "input_ids": ids, "attention_mask": am, "mm_token_type_ids": tt,
        "prompt_len": torch.tensor([f["prompt_len"] for f in feats]),
        "seq_lens": torch.tensor(lens),
        "pixel_values": torch.cat([f["pixel_values"] for f in feats], 0),
        "image_grid_thw": torch.cat([f["image_grid_thw"] for f in feats], 0),
        "clip_ids": [f["clip_id"] for f in feats],
    }

def block_loss(logits, labels, block_size):
    B, L, V = logits.shape
    w = torch.tensor([math.exp(-k / block_size) for k in range(block_size)], device=logits.device, dtype=logits.dtype)
    pw = w.repeat((L + block_size - 1) // block_size)[:L]
    ce = F.cross_entropy(logits.reshape(-1, V).float(), labels.reshape(-1), ignore_index=-100, reduction="none").view(B, L)
    valid = (labels != -100).float()
    loss = (ce * pw.float() * valid).sum() / valid.sum().clamp(min=1)
    uce = (ce * valid).sum() / valid.sum().clamp(min=1)
    return loss, uce, int(valid.sum().item())

def train_step(vlm, draft, embed_tokens, lm_head, batch, tlids, block_size, rope, device,
               overlapping=True, random_mask=True, partial=True, max_blocks_per_sample=16):
    ids = batch["input_ids"].to(device); am = batch["attention_mask"].to(device)
    tt = batch["mm_token_type_ids"].to(device)
    pv = batch["pixel_values"].to(device, torch.bfloat16); grid = batch["image_grid_thw"].to(device)
    with torch.no_grad():
        vlm.model.rope_deltas = None
        out = vlm(input_ids=ids, attention_mask=am, pixel_values=pv, image_grid_thw=grid,
                  mm_token_type_ids=tt, use_cache=False, output_hidden_states=True, return_dict=True)
        hs = out.hidden_states
        if not hasattr(train_step, "_chk"):
            print(f"  [target] hidden_states tuple len={len(hs)} (expect n_layers+1={vlm.config.get_text_config().num_hidden_layers+1}); "
                  f"shape={tuple(hs[1].shape)}; grid={tuple(grid.shape)} pv={tuple(pv.shape)}", flush=True)
            train_step._chk = True
        target_hidden = extract_context_feature(hs, tlids)
        pos3d = get_target_3d_position_ids_cosmos3(vlm, ids, grid, tt, am) if rope == "3d" else None
    del out, hs

    B = ids.shape[0]; plens = batch["prompt_len"].tolist(); slens = am.sum(1).tolist()
    all_logits, all_labels = [], []
    for b in range(B):
        p, s = int(plens[b]), int(slens[b])
        if s <= p + 1: continue
        if overlapping:
            starts = list(range(p, s - 1)) if partial else list(range(p, s - block_size))
            if len(starts) > max_blocks_per_sample: starts = sorted(random.sample(starts, max_blocks_per_sample))
        else:
            nb = max(1, (s - p + block_size - 2) // block_size)
            starts = sorted(set(min(p + i * block_size, s - 2) for i in range(nb)))
        if not starts: continue
        for st in starts:
            en = st + block_size
            if en > s:
                blk = torch.full((1, block_size), MASK_ID, dtype=torch.long, device=device)
                blk[:, : s - st] = ids[b:b + 1, st:s]
            else:
                blk = ids[b:b + 1, st:en].clone()
            nm = block_size - 1
            if random_mask:
                k = int(torch.randint(1, nm + 1, (1,)).item())
                mpos = torch.randperm(nm)[:k] + 1
            else:
                mpos = torch.arange(1, block_size)
            blk[:, mpos] = MASK_ID
            noise = embed_tokens(blk)
            ctx = target_hidden[b:b + 1, :st, :]
            if rope == "3d":
                pv_b = pos3d[:, b:b + 1, :s]
                ext = pv_b[:, :, -1:] + torch.arange(1, block_size + 1, device=device).view(1, 1, -1)
                full = torch.cat([pv_b, ext], -1)
                pos = full[:, :, : st + block_size]
            else:
                pos = torch.arange(st + block_size, device=device).unsqueeze(0)
            dh = draft(target_hidden=ctx, noise_embedding=noise, position_ids=pos)
            logits = lm_head(dh[:, -(block_size - 1):, :])
            lab = torch.full((1, block_size - 1), -100, dtype=torch.long, device=device)
            nreal = min(s, en) - (st + 1)
            if nreal > 0: lab[:, :nreal] = ids[b:b + 1, st + 1: st + 1 + nreal]
            keep = torch.zeros(block_size - 1, dtype=torch.bool, device=device); keep[mpos - 1] = True
            lab[:, ~keep] = -100
            all_logits.append(logits); all_labels.append(lab)
    if not all_logits: return None
    loss, uce, ntok = block_loss(torch.cat(all_logits, 1), torch.cat(all_labels, 1), block_size)
    return loss, uce, ntok, len(all_logits)

@torch.no_grad()
def run_val(vlm, draft, embed_tokens, lm_head, loader, tlids, block_size, rope, device, max_batches=None):
    draft.eval(); tot = n = 0.0; nb = 0
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches: break
        with torch.autocast("cuda", dtype=torch.bfloat16):
            r = train_step(vlm, draft, embed_tokens, lm_head, batch, tlids, block_size, rope, device,
                           overlapping=False, random_mask=False, partial=True)
        if r is None: continue
        tot += r[1].item() * r[2]; n += r[2]; nb += 1
    draft.train()
    return (tot / max(n, 1)), nb

def wrap_ckpt(sd, args, tlids):
    return {"state_dict": sd, "mask_token_id": MASK_ID, "num_draft_layers": args.num_draft_layers,
            "block_size": args.block_size, "rope": args.rope, "target_layer_ids": tlids,
            "target": "Alpamayo2-Edge", "num_target_features": args.num_target_features}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_path", required=True)
    ap.add_argument("--target_outputs_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--val_uuids_file", default=None); ap.add_argument("--test_uuids_file", default=None)
    ap.add_argument("--num_draft_layers", type=int, default=2)
    ap.add_argument("--block_size", type=int, default=16)
    ap.add_argument("--num_target_features", type=int, default=5)
    ap.add_argument("--target_layer_ids", default=None)
    ap.add_argument("--rope", choices=["1d", "3d"], default="1d")
    ap.add_argument("--num_epochs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup_ratio", type=float, default=0.04)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum_steps", type=int, default=4)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--max_clips", type=int, default=None)
    ap.add_argument("--no_overlapping", action="store_true"); ap.add_argument("--no_random_mask", action="store_true")
    ap.add_argument("--no_partial", action="store_true")
    ap.add_argument("--max_blocks_per_sample", type=int, default=16)
    ap.add_argument("--val_batches", type=int, default=100)
    ap.add_argument("--save_interval", type=int, default=500)
    ap.add_argument("--log_interval", type=int, default=50)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(args.seed); random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "config.json"), "w") as f: json.dump(vars(args), f, indent=2)

    from alpamayo2_edge.checkpoint import load_model
    print(f"Loading target {args.target_path} ...", flush=True)
    model, _ = load_model(args.target_path, device="cuda", dtype="bfloat16", attn_implementation="sdpa")
    model.eval()
    for p in model.parameters(): p.requires_grad = False
    vlm = model.vlm
    embed_tokens, lm_head = get_cosmos3_embed_and_head(vlm)
    n_tl = vlm.config.get_text_config().num_hidden_layers
    tlids = [int(x) for x in args.target_layer_ids.split(",")] if args.target_layer_ids else \
        build_target_layer_ids(n_tl, args.num_target_features)
    draft = build_draft(model, args.rope, num_draft_layers=args.num_draft_layers, block_size=args.block_size,
                        mask_token_id=MASK_ID, target_layer_ids=tlids).to(device).train()
    npar = sum(p.numel() for p in draft.parameters())
    print(f"Draft {args.rope} L{args.num_draft_layers} b{args.block_size}: {npar/1e6:.1f}M params, target_layer_ids={tlids}", flush=True)

    val_uuids = json.load(open(args.val_uuids_file)) if args.val_uuids_file else []
    test_uuids = json.load(open(args.test_uuids_file)) if args.test_uuids_file else []
    train_ds = A2ETargetOutputDataset(args.target_outputs_dir, exclude_uuids=set(val_uuids) | set(test_uuids), max_samples=args.max_clips)
    val_ds = A2ETargetOutputDataset(args.target_outputs_dir, include_uuids=val_uuids) if val_uuids else None
    print(f"train clips={len(train_ds)} val clips={len(val_ds) if val_ds else 0}", flush=True)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        collate_fn=collate, pin_memory=True, drop_last=True, persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate) if val_ds else None

    opt = AdamW(draft.parameters(), lr=args.lr, weight_decay=0.01)
    total = max(args.num_epochs * len(loader) // args.grad_accum_steps, 1)
    warm = int(args.warmup_ratio * total)
    sched = LambdaLR(opt, lambda s: s / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    print(f"LR schedule: total_steps={total} warmup={warm}", flush=True)

    gstep = 0; start_epoch = 0; start_step = 0
    if args.resume:
        rp = os.path.join(args.resume, "resume.pt") if os.path.isdir(args.resume) else args.resume
        if os.path.exists(rp):
            ck = torch.load(rp, map_location=device, weights_only=False)
            draft.load_state_dict(ck["draft"]); opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
            gstep = ck["global_step"]; start_epoch = ck["epoch"]; start_step = ck.get("step_in_epoch", 0) + 1
            print(f"Resumed from {rp}: epoch={start_epoch+1} step={start_step} global_step={gstep}", flush=True)

    hist_path = os.path.join(args.output_dir, "history.jsonl")
    last_save = -1
    for epoch in range(start_epoch, args.num_epochs):
        t0 = time.time(); ewce = euce = 0.0; ecount = 0; ntoks = 0
        opt.zero_grad(set_to_none=True)
        skip = start_step if epoch == start_epoch else 0
        for i, batch in enumerate(loader):
            if i < skip: continue
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    r = train_step(vlm, draft, embed_tokens, lm_head, batch, tlids, args.block_size, args.rope, device,
                                   overlapping=not args.no_overlapping, random_mask=not args.no_random_mask,
                                   partial=not args.no_partial, max_blocks_per_sample=args.max_blocks_per_sample)
                if r is None: continue
                loss, uce, ntok, nblk = r
                (loss / args.grad_accum_steps).backward()
                ewce += loss.item(); euce += uce.item(); ecount += 1; ntoks += ntok
            except Exception as e:
                print(f"  skip batch {i} ({batch.get('clip_ids')}): {type(e).__name__}: {e}", flush=True)
                if "out of memory" in str(e).lower(): torch.cuda.empty_cache()
                opt.zero_grad(set_to_none=True); continue
            if (i + 1) % args.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(draft.parameters(), args.max_grad_norm)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); gstep += 1
            if (i + 1) % args.log_interval == 0 and ecount:
                el = time.time() - t0
                print(f"  epoch {epoch+1} step {i+1}/{len(loader)} | wce={ewce/ecount:.4f} ce={euce/ecount:.4f} | "
                      f"lr={sched.get_last_lr()[0]:.2e} | {ecount/el:.2f} samples/s | {ntoks/ecount:.0f} masked tok/sample", flush=True)
            if gstep > 0 and gstep % args.save_interval == 0 and gstep != last_save:
                torch.save({"draft": draft.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                            "global_step": gstep, "epoch": epoch, "step_in_epoch": i},
                           os.path.join(args.output_dir, "resume.pt.tmp"))
                os.replace(os.path.join(args.output_dir, "resume.pt.tmp"), os.path.join(args.output_dir, "resume.pt"))
                last_save = gstep
        avg_wce = ewce / max(ecount, 1); avg_uce = euce / max(ecount, 1)
        ck_path = os.path.join(args.output_dir, f"draft_epoch_{epoch+1}.pt")
        torch.save(wrap_ckpt(draft.state_dict(), args, tlids), ck_path)
        torch.save({"draft": draft.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "global_step": gstep, "epoch": epoch + 1, "step_in_epoch": -1},
                   os.path.join(args.output_dir, "resume.pt.tmp"))
        os.replace(os.path.join(args.output_dir, "resume.pt.tmp"), os.path.join(args.output_dir, "resume.pt"))
        vce, vnb = run_val(vlm, draft, embed_tokens, lm_head, val_loader, tlids, args.block_size, args.rope, device,
                           max_batches=args.val_batches) if val_loader else (float("nan"), 0)
        rec = {"epoch": epoch + 1, "train_wce": avg_wce, "train_ce": avg_uce, "val_ce_fullmask": vce, "val_batches": vnb,
               "global_step": gstep, "samples": ecount, "minutes": (time.time() - t0) / 60}
        print(f"Epoch {epoch+1}/{args.num_epochs} | " + json.dumps(rec), flush=True)
        with open(hist_path, "a") as f: f.write(json.dumps(rec) + "\n")
        start_step = 0
    torch.save(wrap_ckpt(draft.state_dict(), args, tlids), os.path.join(args.output_dir, "draft_final.pt"))
    print("TRAINING_DONE", flush=True)

if __name__ == "__main__":
    main()
