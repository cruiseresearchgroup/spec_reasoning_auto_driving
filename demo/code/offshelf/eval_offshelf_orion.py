import sys, types
from pathlib import Path

import torch
from transformers import LlamaForCausalLM

class _LlavaStub:
    @staticmethod
    def from_pretrained(path, torch_dtype=torch.float16, **kw):
        lm = LlamaForCausalLM.from_pretrained(path, dtype=torch_dtype)
        lm.get_model = lambda: lm.model
        print(f"[stub] LlamaForCausalLM from {path} dtype={torch_dtype} layers={lm.config.num_hidden_layers} "
              f"vocab={lm.config.vocab_size}", flush=True)
        return lm

mm = types.ModuleType("mmcv"); mu = types.ModuleType("mmcv.utils"); ml = types.ModuleType("mmcv.utils.llava_llama")
ml.LlavaLlamaForCausalLM = _LlavaStub
mm.utils = mu; mu.llava_llama = ml
sys.modules.setdefault("mmcv", mm); sys.modules["mmcv.utils"] = mu; sys.modules["mmcv.utils.llava_llama"] = ml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import eval_orion_spec_e2e as E
import run_demo_orion as R

def _ar_generate(lm, embed, lm_head, ctx_emb, max_new, dev):
    toks, pf_ms, dec_ms = R.ar_generate(lm, embed, ctx_emb, max_new, dev)
    return toks, pf_ms / 1000.0, dec_ms / 1000.0

def _spec_generate(lm, embed, lm_head, draft, tlids, K, ctx_emb, max_new, dev):
    toks, pf_ms, dec_ms, n_iter, acc_total, _acc_list = R.spec_generate(lm, embed, lm_head, draft, tlids, K, ctx_emb, max_new, dev)
    return toks, pf_ms / 1000.0, dec_ms / 1000.0, n_iter, acc_total

E.ar_generate = _ar_generate
E.spec_generate = _spec_generate

if __name__ == "__main__":
    E.main()
