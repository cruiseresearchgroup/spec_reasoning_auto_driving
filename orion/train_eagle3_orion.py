import argparse, glob, os, sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = "/path/to/workspace"
sys.path.insert(0, f"{ROOT}/code/alpamayo15_repo/scripts/python/training")
sys.path.insert(0, f"{ROOT}/code/alpamayo15_repo/src_eagle")
from train_dflash_orion import OrionCoT, collate, BOS, DTYPES
from eagle3_draft import Eagle3DraftConfig, Eagle3DraftModel, save_eagle3_ckpt

IMG = -200
VIS_LEN = 529

class _CastHead(nn.Module):
    def __init__(self, head, in_dt):
        super().__init__(); self.head, self.in_dt = head, in_dt
    def forward(self, x):
        return self.head(x.to(self.in_dt)).float()

def build_eagle3_draft_for_llava(lcfg, target_layer_ids, rollout_length=7,
                                 dtype=torch.bfloat16):
    cfg = Eagle3DraftConfig(
        hidden_size=lcfg.hidden_size,
        intermediate_size=lcfg.intermediate_size,
        num_hidden_layers=1,
        num_attention_heads=lcfg.num_attention_heads,
        num_key_value_heads=getattr(lcfg, "num_key_value_heads",
                                    lcfg.num_attention_heads),
        vocab_size=lcfg.vocab_size,
        rms_norm_eps=lcfg.rms_norm_eps,
        rope_theta=getattr(lcfg, "rope_theta", 10000),
        max_position_embeddings=getattr(lcfg, "max_position_embeddings", 4096),
        target_layer_ids=list(target_layer_ids),
        rollout_length=rollout_length,
        mrope_section=None,
        mrope_interleaved=True,
    )
    return Eagle3DraftModel(cfg).to(dtype)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--data_dir", default=f"{ROOT}/data/orion_target_outputs")
    ap.add_argument("--orion_llm", default=f"{ROOT}/models/orion/orion_lm_merged_fp16")
    ap.add_argument("--lm_dtype", default="fp16", choices=list(DTYPES))
    ap.add_argument("--draft_dtype", default="bf16", choices=list(DTYPES))
    ap.add_argument("--exclude_list", default=None, help="file of basenames to hold out")
    ap.add_argument("--target_layer_ids", type=str, default="1,15,28",
                    help="low/mid/high for 32-layer LLaMA (2-1, 16-1, 29-1)")
    ap.add_argument("--rollout_length", type=int, default=7)
    ap.add_argument("--num_epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--save_interval", type=int, default=2000)
    ap.add_argument("--log_interval", type=int, default=50)
    ap.add_argument("--resume", type=str, default=None)
    args = ap.parse_args()

    dev = torch.device("cuda", 0)
    os.makedirs(args.out_dir, exist_ok=True)
    tlids = [int(x) for x in args.target_layer_ids.split(",")]

    print(f"loading ORION LLM from {args.orion_llm}", flush=True)
    from mmcv.utils.llava_llama import LlavaLlamaForCausalLM
    DT, DDT = DTYPES[args.lm_dtype], DTYPES[args.draft_dtype]
    lm = LlavaLlamaForCausalLM.from_pretrained(
        args.orion_llm, torch_dtype=DT).to(dev).eval()
    for p in lm.parameters():
        p.requires_grad = False
    lcfg = lm.config
    embed = lm.get_model().embed_tokens
    lm_head = _CastHead(lm.lm_head, DT)
    print(f"LM dtype={DT} vocab={lcfg.vocab_size} embed_rows={embed.weight.shape[0]} draft dtype={DDT}", flush=True)

    draft = build_eagle3_draft_for_llava(lcfg, tlids, args.rollout_length, dtype=DDT).to(dev)
    draft.train()
    n_params = sum(p.numel() for p in draft.parameters())
    print(f"draft params: {n_params/1e6:.1f}M tlids={tlids} rollout={args.rollout_length}",
          flush=True)

    ds = OrionCoT(args.data_dir, args.max_samples, args.exclude_list)
    dl = DataLoader(ds, batch_size=1, shuffle=True, num_workers=2, collate_fn=collate)
    opt = torch.optim.AdamW(draft.parameters(), lr=args.lr)

    gstep = 0
    start_epoch = 0
    if args.resume and os.path.exists(os.path.join(args.resume, "resume.pt")):
        ck = torch.load(os.path.join(args.resume, "resume.pt"), map_location=dev)
        draft.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"])
        gstep = ck["gstep"]; start_epoch = ck.get("epoch", 0)
        print(f"resumed gstep={gstep} epoch={start_epoch}", flush=True)

    print(f"data={len(ds)}", flush=True)

    for epoch in range(start_epoch, args.num_epochs):
        for d in dl:
            vis = d["vision_embeded"]
            if vis is None:
                continue
            vis = vis.to(dev, DT).unsqueeze(0)
            step_loss, nrounds, acc0_sum = 0.0, 0, 0.0
            opt.zero_grad()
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
                assert inp.shape[1] == T, (inp.shape, T)
                P = ctx_emb.shape[1]
                Lout = out.shape[0]
                with torch.no_grad():
                    to = lm(inputs_embeds=inp, output_hidden_states=True,
                            use_cache=False, return_dict=True)
                target_hiddens = [to.hidden_states[i + 1].detach().to(DDT) for i in tlids]
                target_logits = to.logits.detach().to(DDT)
                del to
                pos = torch.arange(T, device=dev).unsqueeze(0)
                loss_mask = (((pos + 1) >= P) & ((pos + 1) < P + Lout)).long()
                plosses, acces = draft(
                    target_hiddens=target_hiddens,
                    input_ids=draft_ids,
                    embed_tokens=embed,
                    lm_head=lm_head,
                    target_logits=target_logits,
                    loss_mask=loss_mask,
                    attention_mask=torch.ones((1, T), dtype=torch.bool, device=dev),
                    position_ids=None,
                )
                weights = [0.8 ** i for i in range(len(plosses))]
                loss = sum(w * p for w, p in zip(weights, plosses))
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                loss.backward()
                step_loss += float(loss.detach()); nrounds += 1
                acc0_sum += acces[0]
            if nrounds == 0:
                continue
            torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
            opt.step()
            gstep += 1
            if gstep % args.log_interval == 0:
                print(f"epoch {epoch+1} gstep {gstep} loss {step_loss/nrounds:.4f} "
                      f"acc0 {acc0_sum/nrounds:.3f} nrounds {nrounds}", flush=True)
            if gstep % args.save_interval == 0:
                save_eagle3_ckpt(draft, os.path.join(args.out_dir, f"draft_step_{gstep}.pt"))
                rtmp = os.path.join(args.out_dir, "resume.pt.tmp")
                torch.save({"state_dict": draft.state_dict(), "opt": opt.state_dict(),
                            "gstep": gstep, "epoch": epoch}, rtmp)
                os.replace(rtmp, os.path.join(args.out_dir, "resume.pt"))
    save_eagle3_ckpt(draft, os.path.join(args.out_dir, "draft_final.pt"))
    print(f"ORION_EAGLE3_DONE gstep={gstep}", flush=True)

if __name__ == "__main__":
    main()
