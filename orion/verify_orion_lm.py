import argparse, glob, os, sys, time
import torch

ROOT = "/path/to/workspace"
IMG = -200
EOS = 2
BOS = 1

def build_ctx(embed, vis, ctx1):
    pieces, prev = [], 0
    for pos in (ctx1 == IMG).nonzero(as_tuple=True)[0].tolist():
        if pos > prev:
            pieces.append(embed(ctx1[prev:pos].unsqueeze(0)))
        pieces.append(vis)
        prev = pos + 1
    if prev < ctx1.shape[0]:
        pieces.append(embed(ctx1[prev:].unsqueeze(0)))
    return torch.cat(pieces, dim=1)

@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm", required=True)
    ap.add_argument("--data_dir", default=f"{ROOT}/data/orion_target_outputs")
    ap.add_argument("--num_clips", type=int, default=50)
    ap.add_argument("--skip_first", type=int, default=0)
    ap.add_argument("--greedy_clips", type=int, default=10)
    ap.add_argument("--max_new", type=int, default=160)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    args = ap.parse_args()
    dev = torch.device("cuda", 0)
    from mmcv.utils.llava_llama import LlavaLlamaForCausalLM
    t0 = time.time()
    dt = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    lm = LlavaLlamaForCausalLM.from_pretrained(args.lm, torch_dtype=dt).to(dev).eval()
    print(f"loaded {args.lm} vocab={lm.config.vocab_size} embed_rows={lm.get_model().embed_tokens.weight.shape[0]} "
          f"in {time.time()-t0:.0f}s", flush=True)
    embed = lm.get_model().embed_tokens
    files = sorted(glob.glob(os.path.join(args.data_dir, "*.pt")))[args.skip_first:args.skip_first + args.num_clips]
    print(f"clips={len(files)}", flush=True)

    tf_pos = tf_match = 0
    first_mismatch = []
    rounds_exact = rounds_total = 0
    g_exact = g_total = 0
    g_prefix_frac = []
    margins = []
    for fi, f in enumerate(files):
        d = torch.load(f, map_location="cpu")
        vis = d.get("vision_embeded")
        if vis is None:
            continue
        vis = vis.to(dev, dt).unsqueeze(0)
        for ri, r in enumerate(d["rounds"]):
            ctx1 = r["context_ids"].to(dev)
            out = r["output_ids"].to(dev).unsqueeze(0)
            if int(out[0, 0]) == BOS:
                out = out[:, 1:]
            if out.shape[1] < 2:
                continue
            ctx_emb = build_ctx(embed, vis, ctx1)
            inp = torch.cat([ctx_emb, embed(out)], dim=1)
            logits = lm(inputs_embeds=inp, use_cache=False, return_dict=True).logits
            P = ctx_emb.shape[1]
            L = out.shape[1]
            pred = logits[0, P - 1:P - 1 + L].argmax(-1)
            m = (pred == out[0])
            tf_pos += L; tf_match += int(m.sum())
            if (~m).any():
                lg = logits[0, P - 1:P - 1 + L].float()
                mg = lg.gather(1, pred[:, None])[:, 0] - lg.gather(1, out[0][:, None])[:, 0]
                margins.extend(mg[~m].tolist())
            mm = (~m).nonzero(as_tuple=True)[0]
            first_mismatch.append(int(mm[0]) if len(mm) else L)
            rounds_total += 1; rounds_exact += int(bool(m.all()))
            if ri == len(d["rounds"]) - 1 and fi < args.greedy_clips:
                o = lm(inputs_embeds=ctx_emb, use_cache=True, return_dict=True)
                past = o.past_key_values
                tok = o.logits[:, -1:, :].argmax(-1)
                toks = [int(tok)]
                for _ in range(min(args.max_new, L + 8) - 1):
                    if toks[-1] == EOS:
                        break
                    o = lm(inputs_embeds=embed(tok), past_key_values=past, use_cache=True, return_dict=True)
                    past = o.past_key_values
                    tok = o.logits[:, -1:, :].argmax(-1)
                    toks.append(int(tok))
                rec = out[0].tolist()
                k = 0
                while k < min(len(toks), len(rec)) and toks[k] == rec[k]:
                    k += 1
                g_total += 1; g_exact += int(toks == rec)
                g_prefix_frac.append(k / len(rec))
                if fi < 3:
                    print(f"  [{fi} r{ri}] rec_len={len(rec)} gen_len={len(toks)} prefix_match={k} exact={toks == rec}", flush=True)
        if (fi + 1) % 10 == 0:
            print(f"[{fi+1}/{len(files)}] TF agreement={tf_match/max(tf_pos,1):.4f} "
                  f"rounds_exact={rounds_exact}/{rounds_total}", flush=True)
    import statistics
    print("=" * 60)
    print(f"LM {args.lm}")
    print(f"TF_AGREEMENT {tf_match/max(tf_pos,1):.4f} over {tf_pos} positions")
    print(f"TF_ROUNDS_EXACT {rounds_exact}/{rounds_total}  median_first_mismatch={statistics.median(first_mismatch) if first_mismatch else -1}")
    if margins:
        ms = sorted(margins)
        small = sum(1 for x in ms if x < 0.5) / len(ms)
        print(f"MISMATCH_MARGIN n={len(ms)} median={ms[len(ms)//2]:.3f} p90={ms[int(0.9*len(ms))]:.3f} frac<0.5={small:.3f}")
    if g_total:
        print(f"GREEDY_EXACT {g_exact}/{g_total}  mean_prefix_frac={sum(g_prefix_frac)/len(g_prefix_frac):.3f}")
    print("VERIFY_DONE")

if __name__ == "__main__":
    main()
