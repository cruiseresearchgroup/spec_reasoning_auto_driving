# ReasonSpec-VLA: VLAs Acceleration with Reasoning-Aware Speculative Decoding

[Project page](https://cruiseresearchgroup.github.io/spec_reasoning_auto_driving/) · [Checkpoints on Hugging Face](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA) · [Paper (arXiv:2606.31160)](https://arxiv.org/abs/2606.31160)

**Anh-Dung Dinh**<sup>1</sup>, **Simon Khan**<sup>2</sup>, **Flora D. Salim**<sup>1</sup><br>
<sup>1</sup>School of Computer Science and Engineering, UNSW Sydney · <sup>2</sup>Air Force Research Laboratory

![Reasoning-aware speculative decoding: the target encodes cameras and trajectory into tokens, a compact draft proposes the routine reasoning from the trajectory history and text, the target verifies against the visual evidence and rejects proposals in novel scenes](docs/assets/hook.png)

Code, checkpoints and demo for **FlatRoPE** (a 1D rotary draft that reads the trajectory history instead of the vision
tokens) and **Action-aware RL (AARL)** post-training of speculative-decoding drafts, applied to four open driving VLAs:
**Alpamayo-R1**, **Alpamayo-R1.5**, **AutoVLA** and **ORION**, plus the 2B **Alpamayo-2 Edge**. Across the four VLAs the
reasoning step runs 3.47× faster on average with the output text unchanged. The project page (demo, an interactive token-by-token replay of recorded decisions, method and results) is
[`docs/index.html`](docs/index.html), served by GitHub Pages from the `docs/` folder; the video gallery is [`docs/gallery.md`](docs/gallery.md).

## Demo: NVIDIA Jetson AGX Thor, three kinds of input, two VLAs

[![Full demo on an NVIDIA Jetson AGX Thor: autoregressive baseline (left) vs. our FlatRoPE draft with speculative decoding (right) for Alpamayo-R1.5 and Alpamayo-2 Edge, on a PhysicalAI-AV clip, a Sydney dashcam clip and a handheld phone recording](docs/assets/posters/nvidia_thor_demo_preview.gif)](docs/assets/videos/nvidia_thor_demo.mp4)

*Preview at 4× speed; click it for the full video ([`docs/assets/videos/nvidia_thor_demo.mp4`](docs/assets/videos/nvidia_thor_demo.mp4), 2 min 43 s).*

Every latency is measured on the Thor (batch 1, bf16, 12 consecutive decisions per chapter). Left column: the model's own
autoregressive decoding. Right column: the same model with our FlatRoPE draft and speculative decoding. The reasoning text is
identical to the autoregressive baseline on all 12 decisions of every chapter.

| input | model | accepted tokens / step | reasoning speedup | end-to-end speedup |
|---|---|---|---|---|
| PhysicalAI-AV dataset clip | Alpamayo-R1.5 (10B) | 10.0 | 4.7x | 1.41x |
| PhysicalAI-AV dataset clip | Alpamayo-2 Edge (2B) | 9.0 | 3.9x | 1.28x |
| Sydney dashcam (front camera only) | Alpamayo-R1.5 (10B) | 7.3 | 3.4x | 1.48x |
| Sydney dashcam (front camera only) | Alpamayo-2 Edge (2B) | 9.4 | 4.0x | 1.33x |
| handheld phone recording | Alpamayo-R1.5 (10B) | 10.9 | 3.8x | 1.51x |
| handheld phone recording | Alpamayo-2 Edge (2B) | 6.7 | 2.8x | 1.32x |

More videos (per-GPU races for Alpamayo-R1, AutoVLA and ORION on a Jetson AGX Thor, an L40S and an H100 NVL) are on the
demo gallery, [`docs/gallery.md`](docs/gallery.md).

```
reasoning_aware_spec_vla/
├── alpamayo/      Alpamayo-R1 / R1.5: DFlash + EAGLE-3 drafts, FlatRoPE (1D) / 3D M-RoPE, SFT + AARL trainers, evaluators
├── autovla/       AutoVLA (Qwen2.5-VL-3B): speculative_decoding/ package (drop into the official AutoVLA repo)
├── orion/         ORION (LLaVA/LLaMA LM): DFlash / EAGLE-3 drafts, SFT + AARL trainers, evaluators
├── demo/          multi-GPU demo (Jetson AGX Thor / L40S / H100): per-decision runners, race-video renderer, test-off evaluators, figure scripts
├── checkpoints/   released drafts: manifests, table-row mapping, Hugging Face upload script (weights on the Hub)
├── docs/          project page (index.html, style.css, app.js), demo gallery (gallery.md) and their assets (figures, GIF previews, compressed demo MP4s)
└── LICENSE        Apache-2.0 for our code (third-party terms listed below)
```

## What is in the method

* **Two-reasoner decoding.** The unmodified VLA is the *deliberative* reasoner (verifier); a small block-diffusion
  (DFlash) or chain (EAGLE-3) draft is the *routine* reasoner that continues the chain-of-causation from the ego
  trajectory history. Standard speculative decoding keeps the output identical to greedy decoding of the target.
* **FlatRoPE.** The draft uses plain 1D rotary positions instead of the target's 3D M-RoPE. This breaks the rotational
  symmetry of neighbouring vision patches and moves the draft's attention budget from vision tokens to the trajectory
  history. In the code this is the *default* draft (`DFlashDraftModel`, `build_dflash_draft_for_qwen3vl`); the 3D
  baseline is `--use_mrope3d_draft` at training time and `DFlashDraftMRoPE3DModel` / `vlm_spec_generate_3d` at inference.
* **AARL.** A post-training stage on the SFT draft: K rollouts per rejection block, GRPO advantage from an action-quality
  reward (trajectory error of the target's action head on the draft's continuation) plus token match, and a KL anchor to
  a static reference draft (`train_dflash_rl_action_v5*.py`, `train_eagle3_rl_action_v2*.py`, `train_draft_aarl_v5.py`,
  `train_dflash_rl_action_orion.py`).

## Quick start (Alpamayo-R1.5, DFlash FlatRoPE)

```bash
cd alpamayo
# env: follow alpamayo/README.md (uv venv), then
export PYTHONPATH=$PWD/src:$PWD/src/dflash:$PYTHONPATH
export PROCESSOR_PATH=/path/to/Qwen3-VL-2B-Instruct

# 1. cache the target's greedy chain-of-causation outputs for the training clips
python scripts/python/training/generate_target_outputs_alpamayo15.py --target_path /path/to/Alpamayo-1.5-10B \
    --clips_dir /path/to/alpamayo_clips --output_dir /path/to/target_coc_outputs_alpamayo15

# 2. FlatRoPE SFT (default = 1D rotary draft; add --use_mrope3d_draft for the 3D M-RoPE baseline)
torchrun --nproc_per_node=8 scripts/python/training/train_dflash_distillation_v7_alpamayo15.py \
    --target_path /path/to/Alpamayo-1.5-10B --target_outputs_dir /path/to/target_coc_outputs_alpamayo15 \
    --clips_dir /path/to/alpamayo_clips --output_dir runs/r15_dflash_L4_b16_flatrope \
    --num_draft_layers 4 --block_size 16 --num_target_features 5 --num_epochs 30 --lr 1e-4 \
    --allow_partial_blocks --overlapping_blocks --random_mask

# 3. AARL on the SFT draft
torchrun --nproc_per_node=8 scripts/python/training/train_dflash_rl_action_v5_alpamayo15.py \
    --target_path /path/to/Alpamayo-1.5-10B --target_outputs_dir /path/to/target_coc_outputs_alpamayo15 \
    --init_draft_path runs/r15_dflash_L4_b16_flatrope/draft_epoch_16.pt --output_dir runs/r15_aarl \
    --num_draft_layers 4 --block_size 16 --k_samples 32 --k_chunk_size 4 --kl_weight 0.02 --lr 1e-5 --num_epochs 2

# 4. accepted length + reasoning / end-to-end speedup on a clip set (real decoding loop, greedy, batch 1)
python scripts/python/evaluation/eval_spec_alpamayo15.py --target_path /path/to/Alpamayo-1.5-10B \
    --clips_dir /path/to/target_coc_outputs_alpamayo15_offshelf --num_clips 300 --offset 0 \
    --draft aarl:../checkpoints/alpamayo_r15/dflash_L4_b16_flatrope_aarl_e8_s8250_offshelf.pt:4:16:1d --output_json out.json
```
Step 4 needs no local weights: [`alpamayo_r15/dflash_L4_b16_flatrope_aarl_e8_s8250_offshelf.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/alpamayo_r15/dflash_L4_b16_flatrope_aarl_e8_s8250_offshelf.pt) is downloaded from the Hugging Face Hub
when the path does not exist. Further drafts are added with more `--draft name:path:layers:block:1d|3d` entries.

Alpamayo-R1 uses the same scripts without the `_alpamayo15` suffix (`generate_target_outputs.py`,
`train_dflash_distillation_v7.py`, `train_dflash_rl_action_v5.py`, evaluator `e2e_spec_test.py`). EAGLE-3 drafts:
`train_eagle3*.py`, `train_eagle3_rl_action_v2*.py`, `eval_eagle3_spec_alpamayo15.py` / `e2e_eagle3_spec_test*.py`.
AutoVLA and ORION: see `autovla/README.md` and `orion/README.md`.

## Checkpoints

One draft checkpoint per target model is on the [Hugging Face Hub](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA) (6 GB in total):

| target | checkpoint (link to the file on the Hub) | draft |
|---|---|---|
| Alpamayo-R1 | [`alpamayo_r1/dflash_L4_b16_flatrope_aarl_e15_s18750.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/alpamayo_r1/dflash_L4_b16_flatrope_aarl_e15_s18750.pt) | DFlash L4, K16, FlatRoPE + AARL |
| Alpamayo-R1.5 | [`alpamayo_r15/dflash_L4_b16_flatrope_aarl_e8_s8250_offshelf.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/alpamayo_r15/dflash_L4_b16_flatrope_aarl_e8_s8250_offshelf.pt) | DFlash L4, K16, FlatRoPE + AARL |
| Alpamayo-2 Edge | [`alpamayo2_edge/dflash_L2_b16_flatrope_sft_e11.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/alpamayo2_edge/dflash_L2_b16_flatrope_sft_e11.pt) | DFlash L2, K16, FlatRoPE |
| AutoVLA | [`autovla/dflash_L3_b8_flatrope_aarl_s2500.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/autovla/dflash_L3_b8_flatrope_aarl_s2500.pt) | DFlash L3, K8, FlatRoPE + AARL |
| ORION | [`orion/dflash_L4_b16_flatrope_aarl_final.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/orion/dflash_L4_b16_flatrope_aarl_final.pt) | DFlash L4, K16, FlatRoPE + AARL |

**Automatic download.** Every draft loader in this repository resolves its checkpoint path through `resolve_checkpoint` (`hf_ckpt.py`): a path that exists is used as is; a missing path of the form `<anything>/checkpoints/<target>/<file>.pt` is downloaded from the Hub into that location (needs `huggingface_hub`, which the environments already install; `SPEC_VLA_HF_REPO` overrides the repository). So the commands in the READMEs run without a manual download step. `checkpoints/HF_SELECTION.txt` lists the five files and `checkpoints/hf_upload.py` reproduces the upload; the full set of released checkpoints is described in `checkpoints/README.md`.

**Alpamayo-2 Edge (2B).** The recipe also ports to the Cosmos3-Edge backbone of NVIDIA Alpamayo-2 Edge: see `alpamayo/README.md`, section *Speculative Decoding for Alpamayo-2 Edge* (training / inference code under `alpamayo/scripts/python/training/a2e/` and `alpamayo/src/alpamayo_r1/models/dflash_draft_cosmos3.py`; two draft checkpoints under `checkpoints/alpamayo2_edge/`, the FlatRoPE one on the Hub: [`dflash_L2_b16_flatrope_sft_e11.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/alpamayo2_edge/dflash_L2_b16_flatrope_sft_e11.pt)).


`checkpoints/README.md` lists every released draft with its table row and md5.

Numbers as in Table 1 of the paper: accepted length L per verification step, reasoning speedup and end-to-end speedup
over the target's own autoregressive decoding, on the on-shelf (held-out clips of the training distribution) and off-shelf
(official evaluation split) tests; L40S unless stated.

| target | draft (K) | rotary | on-shelf L / reasoning / e2e | off-shelf L / reasoning / e2e |
|---|---|---|---|---|
| Alpamayo-R1 | DFlash L4 (16) | 3D M-RoPE | 4.73 / 3.04x / 1.46x | 5.36 / 3.54x / 1.51x |
| Alpamayo-R1 | DFlash L4 (16) | FlatRoPE (ours) | 5.10 / 3.24x / 1.50x | 5.33 / 3.54x / 1.51x |
| Alpamayo-R1 | DFlash L4 (16) | FlatRoPE + AARL (ours) | 5.10 / 3.24x / 1.50x | 5.38 / 3.54x / 1.51x |
| Alpamayo-R1 | EAGLE-3 (16) | 3D M-RoPE | 7.03 / 1.78x / 1.32x | 7.74 / 1.96x / 1.36x |
| Alpamayo-R1 | EAGLE-3 (16) | FlatRoPE (ours) | 6.92 / 1.74x / 1.30x | 7.79 / 1.98x / 1.38x |
| Alpamayo-R1 | EAGLE-3 (16) | FlatRoPE + AARL (ours) | 7.07 / 1.80x / 1.31x | 7.81 / 2.02x / 1.41x |
| Alpamayo-R1.5 | DFlash L4 (16) | 3D M-RoPE | 5.63 / 3.72x / 1.51x | 6.56 / 4.51x / 1.55x |
| Alpamayo-R1.5 | DFlash L2 (8) | FlashDrive (released drafter) | 3.52 / 2.46x / 1.38x | 3.58 / 2.51x / 1.38x |
| Alpamayo-R1.5 | DFlash L4 (16) | FlatRoPE (ours) | 5.80 / 3.93x / 1.53x | 6.62 / 4.66x / 1.56x |
| Alpamayo-R1.5 | DFlash L4 (16) | FlatRoPE + AARL (ours) | 5.86 / 3.99x / 1.54x | 6.66 / 4.70x / 1.57x |
| Alpamayo-R1.5 | EAGLE-3 (16) | 3D M-RoPE | 7.29 / 1.80x / 1.30x | 8.59 / 2.13x / 1.37x |
| Alpamayo-R1.5 | EAGLE-3 (16) | FlatRoPE (ours) | 7.69 / 1.90x / 1.32x | 8.72 / 2.17x / 1.37x |
| Alpamayo-R1.5 | EAGLE-3 (16) | FlatRoPE + AARL (ours) | 7.92 / 1.96x / 1.34x | 8.91 / 2.20x / 1.38x |
| AutoVLA | DFlash L3 (8) | 3D M-RoPE | 2.99 / 2.42x / 2.30x | 2.66 / 1.98x / 2.21x |
| AutoVLA | DFlash L3 (8) | FlatRoPE (ours) | 3.07 / 2.43x / 2.38x | 2.73 / 2.19x / 2.19x |
| AutoVLA | DFlash L3 (8) | FlatRoPE + AARL (ours) | 3.07 / 2.45x / 2.39x | 2.74 / 2.28x / 2.28x |
| ORION | DFlash L4 (16) | FlatRoPE (native 1D) | 5.68 / 2.74x / 2.59x | 3.84 / 1.98x / 1.91x |
| ORION | DFlash L4 (16) | FlatRoPE + AARL (ours) | 6.31 / 3.00x / 2.81x | 4.04 / 2.06x / 1.99x |
| ORION | EAGLE-3 (8) | FlatRoPE (native 1D) | 6.38 / 3.83x / 3.48x | 5.54 / 3.34x / 3.08x |
| ORION | EAGLE-3 (8) | FlatRoPE + AARL (ours) | 6.64 / 3.98x / 3.60x | 5.64 / 3.39x / 3.12x |

(accepted tokens per step / end-to-end speedup). Jetson AGX Thor and H100 NVL measurements with identical code are in the
project page and `demo/`.

## Demo code

`demo/` holds the per-decision runners that produced the race videos (AR vs speculative on the same frozen inputs, on a
Jetson AGX Thor, an L40S and an H100 NVL), the renderer, the test-off evaluators used for the appendix figures and the
figure scripts. Compressed sample videos and GIF previews are embedded in `docs/gallery.md`; the full-quality set (170 videos, 5.4 GB) is
distributed with the checkpoints.

## Third-party code and licences

* `alpamayo/` is a fork of [NVlabs/alpamayo](https://github.com/NVlabs/alpamayo) (Apache-2.0); `alpamayo/src/alpamayo1_5`
  mirrors the Alpamayo-1.5 package; `alpamayo/src/dflash` derives from the DFlash reference implementation.
* `autovla/speculative_decoding` is our code; it runs inside the official AutoVLA repository, which is released under the
  UCLA Academic Software License (not redistributed here).
* `orion/` scripts run against the official ORION repository (mmcv-based) for target-output generation; the drafts,
  trainers and evaluators themselves are pure PyTorch.
* Our additions are Apache-2.0 (see `LICENSE`).

## Citation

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
