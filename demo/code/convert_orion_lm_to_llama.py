import argparse, glob, json, os
import torch
from transformers import LlamaConfig, LlamaForCausalLM

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()
    c = json.load(open(os.path.join(args.src, "config.json")))
    cfg = LlamaConfig(
        vocab_size=c["vocab_size"], hidden_size=c["hidden_size"], intermediate_size=c["intermediate_size"],
        num_hidden_layers=c["num_hidden_layers"], num_attention_heads=c["num_attention_heads"],
        num_key_value_heads=c.get("num_key_value_heads", c["num_attention_heads"]),
        hidden_act=c["hidden_act"], max_position_embeddings=c["max_position_embeddings"],
        rms_norm_eps=c["rms_norm_eps"], rope_theta=c.get("rope_theta", 10000.0),
        tie_word_embeddings=c.get("tie_word_embeddings", False), bos_token_id=c.get("bos_token_id", 1),
        eos_token_id=c.get("eos_token_id", 2), pad_token_id=c.get("pad_token_id", 0),
        attention_bias=False, mlp_bias=False, torch_dtype="float16",
    )
    cfg.orion_waypoint_token_idx = c.get("waypoint_token_idx")
    cfg._orion_source = args.src
    with torch.device("meta"):
        model = LlamaForCausalLM(cfg)
    sd = {}
    for f in sorted(glob.glob(os.path.join(args.src, "pytorch_model*.bin"))):
        part = torch.load(f, map_location="cpu", weights_only=True)
        for k, v in part.items():
            if k.startswith("model.layers.") or k in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
                sd[k] = v.to(torch.float16)
            else:
                print("skip", k, tuple(v.shape))
        print("loaded", f, len(sd), flush=True)
    model = model.to_empty(device="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    print("missing", missing, "unexpected", unexpected)
    assert not missing and not unexpected
    model = model.to(torch.float16)
    model.save_pretrained(args.dst, safe_serialization=True, max_shard_size="5GB")
    for f in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "tokenizer.json"):
        p = os.path.join(args.src, f)
        if os.path.exists(p):
            os.system(f"cp '{p}' '{args.dst}/'")
    print("CONVERT_DONE", args.dst, os.listdir(args.dst))

if __name__ == "__main__":
    main()
