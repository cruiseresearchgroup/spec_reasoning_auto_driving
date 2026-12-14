import argparse
import os

import torch

from mmcv.utils import Config, load_checkpoint, wrap_fp16_model
from mmcv.models import build_model
from mmcv.datasets import build_dataset, build_dataloader

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("checkpoint")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split", choices=["val", "train"], default="train")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-samples", type=int, default=None,
                    help="cap on samples processed in THIS shard")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    return ap.parse_args()

class RoundRecorder:

    def __init__(self):
        self.rounds = []
        self.vision = None

    def record(self, context_ids, images, output_ids):
        self.rounds.append({
            "context_ids": context_ids.detach().to("cpu", torch.int64).squeeze(0),
            "output_ids": output_ids.detach().to("cpu", torch.int64).squeeze(0),
        })
        if self.vision is None and images is not None:
            self.vision = images.detach().to("cpu", torch.float16).squeeze(0)

    def flush(self):
        out = {"rounds": self.rounds, "vision_embeded": self.vision}
        self.rounds, self.vision = [], None
        return out

def patch_generate(lm_head, recorder, max_new_tokens):
    orig_generate = lm_head.generate

    def wrapped(inputs=None, images=None, **kw):
        kw.pop("do_sample", None)
        kw.pop("temperature", None)
        kw.pop("top_p", None)
        kw["max_new_tokens"] = max_new_tokens
        out = orig_generate(inputs=inputs, images=images,
                            do_sample=False, **kw)
        recorder.record(inputs, images, out)
        return out

    lm_head.generate = wrapped

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = Config.fromfile(args.config)
    if args.split == "train":
        cfg.data.test.ann_file = cfg.data.test.ann_file.replace(
            "b2d_infos_val.pkl", "b2d_infos_train.pkl")

    dataset = build_dataset(cfg.data.test)
    n = len(dataset)
    idxs = list(range(args.shard, n, args.num_shards))
    if args.max_samples:
        idxs = idxs[: args.max_samples]
    print(f"dataset={n} shard {args.shard}/{args.num_shards} -> {len(idxs)} samples")

    data_loader = build_dataloader(
        dataset, samples_per_gpu=1, workers_per_gpu=2,
        dist=False, shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    fp16_cfg = cfg.get("fp16", None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, args.checkpoint, map_location="cpu")
    model = model.cuda().eval()
    from torch.nn import DataParallel
    model = DataParallel(model, device_ids=[0])

    recorder = RoundRecorder()
    core = model.module
    patch_generate(core.lm_head, recorder, args.max_new_tokens)
    tokenizer = core.tokenizer

    wanted = set(idxs)
    remaining = set(idxs)
    done = skip = fail = 0
    with torch.no_grad():
        for i, data in enumerate(data_loader):
            if i not in wanted:
                continue
            remaining.discard(i)
            token = None
            try:
                metas = data["img_metas"][0].data[0][0]
                token = metas.get("sample_idx", metas.get("token", f"idx{i}"))
            except Exception:
                token = f"idx{i}"
            out_p = os.path.join(args.out_dir, f"{token}.pt")
            if os.path.exists(out_p):
                skip += 1
                recorder.flush()
                continue
            try:
                model(data, return_loss=False)
            except Exception as e:
                print(f"[{i}] {token} FORWARD_FAIL {type(e).__name__}: {str(e)[:100]}",
                      flush=True)
                recorder.flush(); fail += 1
                if not remaining: break
                continue
            rec = recorder.flush()
            if not rec["rounds"]:
                print(f"[{i}] {token} NO_ROUNDS (skipped sample?)", flush=True)
                continue
            rec["token"] = str(token)
            rec["texts"] = [
                tokenizer.decode(r["output_ids"], skip_special_tokens=True)
                for r in rec["rounds"]]
            torch.save(rec, out_p)
            done += 1
            if done % 10 == 0:
                print(f"progress: done={done} skip={skip} last={token} "
                      f"rounds={len(rec['rounds'])} txt0={rec['texts'][0][:50]!r}",
                      flush=True)
            if not remaining:
                break
    print(f"GEN_ORION_DONE shard={args.shard} done={done} skip={skip} fail={fail}")

if __name__ == "__main__":
    main()
