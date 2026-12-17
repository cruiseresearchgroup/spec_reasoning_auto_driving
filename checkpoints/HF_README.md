---
license: other
license_name: see-licence-of-each-target-model
tags:
- speculative-decoding
- autonomous-driving
- vision-language-action
- draft-model
- dflash
- eagle-3
library_name: pytorch
---

# Draft checkpoints: reasoning-aware speculative decoding for driving VLAs

Draft models (DFlash block-diffusion and EAGLE-3) that accelerate the chain-of-causation reasoning of driving
vision-language-action models without changing their outputs (greedy verification, text identical to autoregressive decoding).
Targets: NVIDIA Alpamayo-R1 (10B), Alpamayo-R1.5 (10B), Alpamayo-2 Edge (2B, Cosmos3-Edge backbone), AutoVLA, ORION.
The target models are **not** included; download them from their original sources.

Layout: `<target>/<draft>.pt`. Code, training recipes and evaluation scripts: https://github.com/cruiseresearchgroup/spec_reasoning_auto_driving (its loaders download these files automatically when the local path `checkpoints/<target>/<draft>.pt` is missing).

| file | target | draft | held-out accepted tokens / step |
|---|---|---|---|
| [`alpamayo_r1/dflash_L4_b16_flatrope_aarl_e15_s18750.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/alpamayo_r1/dflash_L4_b16_flatrope_aarl_e15_s18750.pt) | Alpamayo-R1 (10B) | DFlash L4, block 16, FlatRoPE + AARL | test-on 5.03 / test-off 5.38 (SFT epoch 15: on 5.06 / off 5.31) |
| [`alpamayo_r15/dflash_L4_b16_flatrope_aarl_e8_s8250_offshelf.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/alpamayo_r15/dflash_L4_b16_flatrope_aarl_e8_s8250_offshelf.pt) | Alpamayo-R1.5 (10B) | DFlash L4, block 16, FlatRoPE + AARL | test-off 6.66 (SFT epoch 8: on 5.80 / off 6.62) |
| [`alpamayo2_edge/dflash_L2_b16_flatrope_sft_e11.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/alpamayo2_edge/dflash_L2_b16_flatrope_sft_e11.pt) | Alpamayo-2 Edge (2B) | DFlash L2, block 16, FlatRoPE | test 5.64 / test-off 6.00 (reasoning clips) |
| [`autovla/dflash_L3_b8_flatrope_aarl_s2500.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/autovla/dflash_L3_b8_flatrope_aarl_s2500.pt) | AutoVLA | DFlash L3, block 8, FlatRoPE + AARL | test-off 2.74 (SFT: on 3.07 / off 2.73) |
| [`orion/dflash_L4_b16_flatrope_aarl_final.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/orion/dflash_L4_b16_flatrope_aarl_final.pt) | ORION | DFlash L4, block 16, FlatRoPE + AARL | test-on 6.31 / test-off 4.04 |

One checkpoint per target model; Table 1 of the paper reports means over three training seeds, the numbers above are the values measured for each released file. `MANIFEST_*.tsv` list every checkpoint of the full release with md5; `HF_SELECTION.txt`
names the five uploaded here.

Loading (DFlash): `load_draft_checkpoint` in `alpamayo/src/alpamayo_r1/models/dflash_draft.py` (R1 / R1.5) or
`dflash_draft_cosmos3.py` (Alpamayo-2 Edge); files hold `{state_dict, mask_token_id, num_draft_layers, block_size, ...}`,
AARL files wrap the same under `state_dict`.

Paper: [VLAs Acceleration with Reasoning-Aware Speculative Decoding](https://arxiv.org/abs/2606.31160) (arXiv:2606.31160).

Authors: Anh-Dung Dinh (UNSW Sydney), Simon Khan (Air Force Research Laboratory), Flora D. Salim (UNSW Sydney).

```bibtex
@article{dinh2026reasoningaware,
  title         = {VLAs Acceleration with Reasoning-Aware Speculative Decoding},
  author        = {Dinh, Anh Dung and Khan, Simon and Salim, Flora},
  journal       = {arXiv preprint arXiv:2606.31160},
  eprint        = {2606.31160},
  archivePrefix = {arXiv},
  year          = {2026},
  url           = {https://arxiv.org/abs/2606.31160}
}
```
