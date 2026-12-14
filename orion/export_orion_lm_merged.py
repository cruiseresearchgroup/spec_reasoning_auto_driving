import argparse, gc, json, os, pickle, shutil, zipfile
import numpy as np
import torch

PREFIX = "lm_head.base_model.model."
LORA_SCALE = 16 / 16

class Stub:
    def __init__(self, key, dtype): self.key, self.dtype = key, dtype

def _rebuild(storage, offset, size, stride, *a, **k):
    return ("T", storage, offset, tuple(size), tuple(stride))

class LazyUnpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        if name == "_rebuild_tensor_v2": return _rebuild
        if name == "_rebuild_parameter": return lambda t, *a, **k: t
        if mod.startswith("torch") and name.endswith("Storage"): return name
        if mod == "collections" and name == "OrderedDict":
            import collections; return collections.OrderedDict
        if mod == "torch._utils":
            return getattr(__import__("torch._utils", fromlist=[name]), name)
        try:
            return super().find_class(mod, name)
        except Exception:
            return lambda *a, **k: None

    def persistent_load(self, pid):
        return Stub(pid[2], pid[1])

NP_DT = {"HalfStorage": np.float16, "FloatStorage": np.float32, "DoubleStorage": np.float64}

class ZipTensors:
    def __init__(self, path):
        self.zf = zipfile.ZipFile(path)
        names = self.zf.namelist()
        self.root = names[0].split("/")[0]
        pkl = [n for n in names if n.endswith("data.pkl")][0]
        obj = LazyUnpickler(self.zf.open(pkl)).load()
        self.sd = obj.get("state_dict", obj) if isinstance(obj, dict) else obj

    def keys(self): return list(self.sd.keys())

    def get(self, k):
        _, st, off, size, stride = self.sd[k]
        raw = self.zf.read(f"{self.root}/data/{st.key}")
        if st.dtype == "BFloat16Storage":
            u = np.frombuffer(raw, dtype=np.uint16).astype(np.int32)
            x = (torch.from_numpy(u) << 16).view(torch.float32)
        else:
            x = torch.from_numpy(np.frombuffer(raw, dtype=NP_DT[st.dtype]).copy()).float()
        n = int(np.prod(size))
        return x[off:off + n].reshape(size)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--base", required=True, help="pretrain_qformer dir (config/tokenizer)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--shard_gb", type=float, default=2.0)
    args = ap.parse_args()
    out_dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    os.makedirs(args.out, exist_ok=True)

    zt = ZipTensors(args.ckpt)
    lm_keys = [k for k in zt.keys() if k.startswith(PREFIX)]
    print(f"Orion.pth: {len(zt.keys())} keys, {len(lm_keys)} under {PREFIX}", flush=True)

    plain, lora = {}, {}
    for k in lm_keys:
        s = k[len(PREFIX):]
        if s.endswith("rotary_emb.inv_freq") or "rotary_emb.cos_cached" in s or "rotary_emb.sin_cached" in s:
            continue
        if s == "weighted_mask":
            continue
        if ".lora_A." in s or ".lora_B." in s:
            mod = s.split(".lora_")[0]
            lora.setdefault(mod, {})["A" if ".lora_A." in s else "B"] = k
            continue
        if s.endswith(".base_layer.weight"):
            plain[s.replace(".base_layer.weight", ".weight")] = ("merge", k)
            continue
        plain[s] = ("copy", k)
    print(f"plain tensors={len(plain)} lora modules={len(lora)}", flush=True)

    shard_bytes = int(args.shard_gb * (1 << 30))
    tmp_files, index_tmp = [], {}
    cur, cur_sz = {}, 0
    n_merged, total, emb_rows = 0, 0, None

    def flush():
        nonlocal cur, cur_sz
        if not cur:
            return
        fn = f"shard_{len(tmp_files):05d}.tmp"
        torch.save(cur, os.path.join(args.out, fn))
        for n in cur:
            index_tmp[n] = len(tmp_files)
        print(f"wrote {fn} ({len(cur)} tensors, {cur_sz/2**30:.2f} GB)", flush=True)
        tmp_files.append(fn)
        cur, cur_sz = {}, 0
        gc.collect()

    for name in sorted(plain):
        how, k = plain[name]
        w = zt.get(k)
        if how == "merge":
            mod = k[len(PREFIX):].replace(".base_layer.weight", "")
            lk = lora.get(mod)
            assert lk and "A" in lk and "B" in lk, f"missing lora for {mod}"
            A, B = zt.get(lk["A"]), zt.get(lk["B"])
            w = w + LORA_SCALE * (B @ A)
            n_merged += 1
            del A, B
        w = w.to(out_dt).contiguous()
        if name == "model.embed_tokens.weight":
            emb_rows = int(w.shape[0])
        sz = w.numel() * w.element_size()
        if cur and cur_sz + sz > shard_bytes:
            flush()
        cur[name] = w; cur_sz += sz; total += sz
        del w
    flush()
    M = len(tmp_files)
    index = {}
    for i, fn in enumerate(tmp_files, 1):
        new = f"pytorch_model-{i:05d}-of-{M:05d}.bin"
        os.rename(os.path.join(args.out, fn), os.path.join(args.out, new))
    for n, i in index_tmp.items():
        index[n] = f"pytorch_model-{i+1:05d}-of-{M:05d}.bin"
    json.dump({"metadata": {"total_size": total}, "weight_map": index},
              open(os.path.join(args.out, "pytorch_model.bin.index.json"), "w"), indent=2)
    print(f"merged {n_merged} LoRA modules (expected 128 = 32 layers x q/k/v/o)", flush=True)
    assert n_merged == 128, n_merged
    assert len(lora) == 128, len(lora)
    assert emb_rows is not None

    cfg = json.load(open(os.path.join(args.base, "config.json")))
    cfg["vocab_size"] = int(emb_rows)
    cfg["waypoint_token_idx"] = int(emb_rows - 1)
    cfg["torch_dtype"] = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[args.dtype]
    cfg["_merged_from"] = os.path.abspath(args.ckpt)
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=2)
    for f in ["generation_config.json", "special_tokens_map.json", "tokenizer_config.json", "tokenizer.model"]:
        p = os.path.join(args.base, f)
        if os.path.exists(p): shutil.copy(p, args.out)
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.base, use_fast=False)
        n_new = tok.add_tokens(["<waypoint_ego>"], special_tokens=True)
        wid = tok("<waypoint_ego>", add_special_tokens=False).input_ids[0]
        assert wid == cfg["waypoint_token_idx"], (wid, cfg["waypoint_token_idx"])
        tok.save_pretrained(args.out)
        print(f"tokenizer saved: added={n_new} waypoint_token_idx={wid} len={len(tok)}", flush=True)
    except Exception as e:
        print(f"WARNING tokenizer step failed: {e}", flush=True)
    print(f"EXPORT_DONE {args.out} vocab={cfg['vocab_size']} shards={M} bytes={total}", flush=True)

if __name__ == "__main__":
    main()
