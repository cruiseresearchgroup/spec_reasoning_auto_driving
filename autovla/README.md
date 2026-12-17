# AutoVLA (Qwen2.5-VL-3B) speculative decoding

Drop this `speculative_decoding/` package into a checkout of the official
[AutoVLA](https://github.com/ucla-mobility/AutoVLA) repository (Academic Software License; install its environment and
download `AutoVLA_PDMS_89.ckpt` and `Qwen2.5-VL-3B-Instruct` as described there). All scripts are run from the AutoVLA root
with `PYTHONPATH=.`.

| file | role |
|---|---|
| `dflash_qwen25vl.py` | DFlash block-diffusion draft for Qwen2.5-VL (`build_dflash_draft`, `load_draft_checkpoint`); 1D rotary (FlatRoPE) by default, the paper's "3D" row is the same draft trained with 3D positions and decoded with 1D positions |
| `eagle3_qwen25vl.py` | EAGLE-3 chain draft |
| `autovla_compat.py` | loads the PDMS checkpoint under transformers 4.49 and 4.57 key layouts |
| `generate_target_outputs.py` | caches the target's greedy outputs (prompt ids, video features, output tokens) per nuPlan clip |
| `train_draft.py`, `train_draft_sft.py` | DFlash SFT (block loss + overlapping blocks + random mask) |
| `train_draft_aarl_v5.py` | AARL: K rollouts per rejection block, action-token reward (`--reward_mode`), KL anchor; `--use_3d_rope` for the 3D variant |
| `train_eagle3.py` | EAGLE-3 SFT |
| `eval_draft.py` | teacher-forced acceptance on cached outputs |
| `eval_e2e_speedup.py` | real decoding loop: AR baseline vs speculative, acceptance, wall-clock speedup |
| `eval_e2e_speedup_cp.py` | **use this one for speedups**: same CLI, AR baseline decodes with explicit `cache_position` (the original baseline degenerates under transformers >= 4.5x and runs to the 512-token cap) |
| `latency_benchmark.py` | batch-1 p50/p95 latencies |

Typical sequence:

```bash
python speculative_decoding/generate_target_outputs.py --target_path AutoVLA_PDMS_89.ckpt --target_config config/sft.yaml \
    --output_dir runs/autovla_target_outputs --max_clips 20000
torchrun --nproc_per_node=4 speculative_decoding/train_draft_sft.py --target_path AutoVLA_PDMS_89.ckpt --target_config config/sft.yaml \
    --output_dir runs/dflash_L3_b8 --num_draft_layers 3 --block_size 8 --num_epochs 10 --lr 1e-4 --overlapping_blocks --random_mask
torchrun --nproc_per_node=4 speculative_decoding/train_draft_aarl_v5.py --target_path AutoVLA_PDMS_89.ckpt --target_config config/sft.yaml \
    --init_draft_path runs/dflash_L3_b8/draft_epoch_8.pt --target_outputs_dir runs/autovla_target_outputs --output_dir runs/dflash_L3_b8_aarl \
    --num_draft_layers 3 --block_size 8 --k_samples 32 --k_chunk_size 4 --kl_weight 0.02 --lr 1e-5
python speculative_decoding/eval_e2e_speedup_cp.py --target_path AutoVLA_PDMS_89.ckpt --target_config config/sft.yaml \
    --draft_path checkpoints/autovla/dflash_L3_b8_flatrope_aarl_s2500.pt --target_outputs_dir runs/autovla_target_outputs_nuplan_test \
    --num_draft_layers 3 --block_size 8 --num_clips 300 --eval_offset 0 --max_new_tokens 512
```
The released draft [`autovla/dflash_L3_b8_flatrope_aarl_s2500.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/autovla/dflash_L3_b8_flatrope_aarl_s2500.pt) is downloaded from the Hugging Face Hub when
`checkpoints/autovla/dflash_L3_b8_flatrope_aarl_s2500.pt` does not exist locally.
