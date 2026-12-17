# ORION speculative decoding

ORION's language model is a LLaVA-style LLaMA (32 layers, 4096 hidden, vocab 32001) with LoRA merged in
(`export_orion_lm_merged.py` produces the merged fp16 LM from the official `Orion.pth`; `verify_orion_lm.py` checks it
reproduces the original greedy outputs). Target-output generation needs the official ORION repository (mmcv, Bench2Drive
data); everything else is plain PyTorch.

| file | role |
|---|---|
| `generate_target_outputs_orion.py` | runs ORION on Bench2Drive clips, caches per sample the vision embedding, the three CoT rounds (context ids + greedy outputs) |
| `export_orion_lm_merged.py`, `verify_orion_lm.py` | merged LM export + check |
| `dflash_draft_llama.py` | DFlash draft for LLaMA targets (1D rotary; ORION is text-only so there is no 3D variant) |
| `train_dflash_orion.py` | DFlash SFT on the cached CoT rounds |
| `train_dflash_rl_action_orion.py` | AARL with the ORION planner head as action reward (`--planner_path`), KL anchor |
| `train_eagle3_orion.py`, `train_eagle3_rl_action_orion.py` | EAGLE-3 SFT / AARL |
| `eval_orion_draft_accept.py`, `eval_orion_eagle3_accept_v2.py` | teacher-forced acceptance |
| `eval_orion_spec_e2e.py`, `eval_orion_eagle3_e2e.py` | real decoding loop, AR vs speculative, reasoning and e2e speedup over all CoT rounds |

```bash
python train_dflash_orion.py --orion_llm models/orion_lm_merged_fp16 --data_dir data/orion_target_outputs \
    --out_dir runs/orion_dflash_L4_b16 --num_draft_layers 4 --block_size 16 --num_target_features 5 --num_epochs 3 --lr 1e-4
python train_dflash_rl_action_orion.py --orion_llm models/orion_lm_merged_fp16 --planner_path models/orion_planner.pt \
    --data_dir data/orion_target_outputs --init_draft_path runs/orion_dflash_L4_b16/draft_final.pt --output_dir runs/orion_aarl \
    --num_draft_layers 4 --block_size 16 --k_samples 32 --kl_weight 0.02 --lr 1e-5
python eval_orion_spec_e2e.py --orion_llm models/orion_lm_merged_fp16 --data_dir data/orion_splits/test_off \
    --draft_ckpt checkpoints/orion/dflash_L4_b16_flatrope_aarl_final.pt --num_draft_layers 4 --block_size 16 --num_clips 300 --skip_first 0
```
The released draft [`orion/dflash_L4_b16_flatrope_aarl_final.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/orion/dflash_L4_b16_flatrope_aarl_final.pt) is downloaded from the Hugging Face Hub when
`checkpoints/orion/dflash_L4_b16_flatrope_aarl_final.pt` does not exist locally.
Under transformers >= 4.57 use `demo/code/offshelf/eval_offshelf_orion.py`, which runs the same evaluator on a
`LlamaForCausalLM` export with `DynamicCache` (the legacy tuple cache is no longer accepted).
