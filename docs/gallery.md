# VLAs Acceleration with Reasoning-Aware Speculative Decoding

**FlatRoPE + Action-aware RL:** a *routine reasoner* (the draft) that reads the trajectory history and a *heavy reasoner* (the unmodified VLA) that reads the scene, cooperating through speculative decoding.

**Anh-Dung Dinh**<sup>1</sup> · **Simon Khan**<sup>2</sup> · **Flora D. Salim**<sup>1</sup>

<sup>1</sup>School of Computer Science and Engineering, UNSW Sydney · <sup>2</sup>Air Force Research Laboratory

[Paper (arXiv:2606.31160)](https://arxiv.org/abs/2606.31160) · [Code](https://github.com/cruiseresearchgroup/spec_reasoning_auto_driving) · [Checkpoints](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA) · [Watch](#watch-autoregressive-vs-ours-in-real-time) · [Demo videos](#demo-the-same-scene-autoregressive-vs-speculative-on-three-gpus) · [Results](#main-results)

![Reasoning-aware speculative decoding framework: the target encodes visual features and trajectory data into tokens; a compact draft generates reasoning proposals from the trajectory history and text, the target verifies them against the visual evidence](assets/hook.png)

*The target model encodes visual features and trajectory data into tokens, which a compact draft model then uses to generate reasoning proposals. While the target keeps a broad visual focus, the draft prioritises the historical trajectory and text patterns to perform lightweight, routine reasoning. In a novel scenario the two disagree, the target rejects the proposal and a new round of proposals follows, so the output never changes.*

## Full demo: NVIDIA Jetson AGX Thor, three kinds of input, two VLAs

[![Full demo on an NVIDIA Jetson AGX Thor: autoregressive baseline vs. our FlatRoPE draft with speculative decoding for Alpamayo-R1.5 and Alpamayo-2 Edge, on a PhysicalAI-AV clip, a Sydney dashcam clip and a handheld phone recording](assets/posters/nvidia_thor_demo_preview.gif)](assets/videos/nvidia_thor_demo.mp4)

Preview at 4× speed; click for the full video (2 min 43 s). All latencies measured on the Thor, 12 consecutive decisions per chapter; the reasoning text is identical to the autoregressive baseline on every decision. End-to-end speedup 1.41–1.51× for Alpamayo-R1.5 and 1.28–1.33× for Alpamayo-2 Edge (reasoning step 3.4–4.7× and 2.8–4.0×).

## Abstract

Modern Vision-Language-Action (VLA) planners for autonomous driving emit a long autoregressive reasoning trace before producing a trajectory, incurring latency that is untenable under real-time driving constraints. We observe that driving reasoning has two qualitatively different modes: routine situations yield short, highly predictable traces, while unusual cases demand genuine grounding in visual context. We therefore split reasoning into two specialised paths cooperating under a speculative decoding framework: a routine reasoner (draft) that predicts the continuation from trajectory history and text prompt, and a heavy reasoner (the unmodified VLA target) that resolves novel cases from current visual evidence. Unlike standard speculative decoding, the draft is not a smaller replica of the target; the two are trained to read information differently. We realise this with **FlatRoPE**, a 1D rotary embedding that breaks the rotational symmetry of the target's 3D M-RoPE to redirect draft attention from visual tokens onto trajectory history, and **Action-aware RL (AARL)**, a post-training stage whose action-quality reward raises draft acceptance rates. Across four driving VLAs, Alpamayo-R1, Alpamayo-R1.5, AutoVLA and ORION, we obtain a 3.47× reduction in reasoning latency without losing reasoning quality.

## Watch: autoregressive vs. ours, in real time

[![Alpamayo-R1.5 on an H100 NVL: autoregressive (top) vs. our speculative decoding (bottom), token stream, stopwatches and course progress](assets/posters/hero_r15_h100_preview.gif)](assets/videos/hero_r15_h100.mp4)

*Alpamayo-R1.5 (10B) on an H100 NVL, everything in real time. The top lane decodes its reasoning one token per forward pass; the bottom lane verifies our FlatRoPE draft and lands a whole block per step (a red flash marks a rejected proposal). Same scene, same decisions, identical text.*

[![Alpamayo-R1.5 on a Jetson AGX Thor: the same race, thinking shown at 2× speed](assets/posters/hero_r15_thor_preview.gif)](assets/videos/hero_r15_thor.mp4)

*The same drive on an NVIDIA Jetson AGX Thor (120 W). Thinking phases are shown at 2× speed, driving at real speed; the stopwatches still show measured time. Reasoning 0.81 s → 0.24 s per decision (3.4×), a decision every 2.3 s instead of 3.3 s.*

## Method in one paragraph

**FlatRoPE.** The target encodes its prompt with 3D M-RoPE: neighbouring vision patches get near-identical rotations, so a draft that copies the target's positions spreads its attention over a redundant visual neighbourhood. Giving the draft plain 1D rotary positions breaks that symmetry; the draft's attention budget moves from the 2,880 vision tokens to the trajectory-history tokens and the text it has already written, which is exactly what routine continuation needs. Nothing changes on the target side, and speculative decoding keeps the output identical to the target's greedy decoding.

**Action-aware RL (AARL).** Supervised distillation only teaches the draft to imitate tokens. AARL post-trains it where it matters: at the blocks the target rejected. For each such block we sample K continuations from the draft, mix each with the ground-truth tokens, decode the action with the target's own action head, and reward continuations whose trajectory stays close to the reference; a KL anchor to a static reference draft keeps the policy stable. The draft learns to spend its rejections on fluent-but-empty connectives rather than on driving terms.

## Demo: the same scene, autoregressive vs. speculative, on three GPUs

Each video replays one driving scene twice in lock-step. The top row is the unmodified VLA decoding its reasoning token by token; the bottom row is the same VLA verifying our draft. Every decision uses the real camera input of that moment, the reasoning text is identical by construction, and the clocks show measured latency on the stated GPU (batch 1, bf16).

### Alpamayo-R1 · FlatRoPE draft · Jetson AGX Thor / L40S / H100 NVL

[![Alpamayo-R1 race, three GPUs](assets/posters/r1_flatrope_c4fc875e_3gpu_preview.gif)](assets/videos/r1_flatrope_c4fc875e_3gpu.mp4)

370 decisions over 10 scenes: 3.35 → 2.35 s per decision on the Jetson (1.43×), 1.10 → 0.79 s on L40S (1.39×), 0.75 → 0.52 s on H100 (1.44×); 8 of 16 draft tokens accepted per step on every GPU.

### Alpamayo-R1.5 · FlatRoPE draft · Jetson / L40S / H100

[![Alpamayo-R1.5 race, three GPUs](assets/posters/r15_flatrope_c4fc875e_3gpu_preview.gif)](assets/videos/r15_flatrope_c4fc875e_3gpu.mp4)

3.18 → 2.24 s (1.42×), 1.05 → 0.77 s (1.37×), 0.70 → 0.49 s (1.45×); 8.9 of 16 accepted.

### Alpamayo-R1.5 · FlatRoPE + AARL · Jetson / H100

[![Alpamayo-R1.5 with the AARL draft](assets/posters/r15_aarl_c4fc875e_2gpu_preview.gif)](assets/videos/r15_aarl_c4fc875e_2gpu.mp4)

The AARL draft on the same scene.

### AutoVLA · FlatRoPE + AARL · Jetson / H100

[![AutoVLA race](assets/posters/autovla_aarl_nuplan_1006_2gpu_preview.gif)](assets/videos/autovla_aarl_nuplan_1006_2gpu.mp4)

nuPlan-test scene, 2 Hz decisions with long chain-of-thought (about 330 tokens): 13.5 → 9.1 s on the Jetson (1.48×), 7.4 → 4.1 s on H100 (1.78×).

### ORION · FlatRoPE + AARL · Jetson / H100

[![ORION race](assets/posters/orion_aarl_route979_2gpu_preview.gif)](assets/videos/orion_aarl_route979_2gpu.mp4)

Bench2Drive clip, three CoT rounds per decision: 15.9 → 9.0 s on the Jetson (1.77×), 3.0 → 1.7 s on H100 (1.81×).

Compressed copies for the page; the full-quality set ships with the checkpoints. Rendered from per-decision logs of the released runners; a list of the scenes is in the repository README.

## Main results

Table 1 of the paper: accepted length L per verification step, reasoning speedup (chain-of-causation decode alone) and end-to-end speedup over the target's own autoregressive decoding, on the **on-shelf** test (held-out clips of the training distribution) and the **off-shelf** test (the targets' official evaluation split). K is the speculation depth per verification; speedups measured on an L40S, batch 1, greedy, bf16. Speculative decoding leaves the output unchanged, so acceptance length is the only quality axis.

| target | draft (K) | rotary | on-shelf L / reasoning / e2e | off-shelf L / reasoning / e2e |
|---|---|---|---|---|
| Alpamayo-R1 | DFlash L4 (16) | 3D M-RoPE | 4.73 / 3.04× / 1.46× | 5.36 / 3.54× / 1.51× |
| Alpamayo-R1 | DFlash L4 (16) | FlatRoPE (ours) | 5.10 / 3.24× / 1.50× | 5.33 / 3.54× / 1.51× |
| Alpamayo-R1 | DFlash L4 (16) | FlatRoPE + AARL (ours) | 5.10 / 3.24× / 1.50× | 5.38 / 3.54× / 1.51× |
| Alpamayo-R1 | EAGLE-3 (16) | 3D M-RoPE | 7.03 / 1.78× / 1.32× | 7.74 / 1.96× / 1.36× |
| Alpamayo-R1 | EAGLE-3 (16) | FlatRoPE (ours) | 6.92 / 1.74× / 1.30× | 7.79 / 1.98× / 1.38× |
| Alpamayo-R1 | EAGLE-3 (16) | FlatRoPE + AARL (ours) | 7.07 / 1.80× / 1.31× | 7.81 / 2.02× / 1.41× |
| Alpamayo-R1.5 | DFlash L4 (16) | 3D M-RoPE | 5.63 / 3.72× / 1.51× | 6.56 / 4.51× / 1.55× |
| Alpamayo-R1.5 | DFlash L2 (8) | FlashDrive (released drafter) | 3.52 / 2.46× / 1.38× | 3.58 / 2.51× / 1.38× |
| Alpamayo-R1.5 | DFlash L4 (16) | FlatRoPE (ours) | 5.80 / 3.93× / 1.53× | 6.62 / 4.66× / 1.56× |
| Alpamayo-R1.5 | DFlash L4 (16) | FlatRoPE + AARL (ours) | 5.86 / 3.99× / 1.54× | 6.66 / 4.70× / 1.57× |
| Alpamayo-R1.5 | EAGLE-3 (16) | 3D M-RoPE | 7.29 / 1.80× / 1.30× | 8.59 / 2.13× / 1.37× |
| Alpamayo-R1.5 | EAGLE-3 (16) | FlatRoPE (ours) | 7.69 / 1.90× / 1.32× | 8.72 / 2.17× / 1.37× |
| Alpamayo-R1.5 | EAGLE-3 (16) | FlatRoPE + AARL (ours) | 7.92 / 1.96× / 1.34× | 8.91 / 2.20× / 1.38× |
| AutoVLA | DFlash L3 (8) | 3D M-RoPE | 2.99 / 2.42× / 2.30× | 2.66 / 1.98× / 2.21× |
| AutoVLA | DFlash L3 (8) | FlatRoPE (ours) | 3.07 / 2.43× / 2.38× | 2.73 / 2.19× / 2.19× |
| AutoVLA | DFlash L3 (8) | FlatRoPE + AARL (ours) | 3.07 / 2.45× / 2.39× | 2.74 / 2.28× / 2.28× |
| ORION | DFlash L4 (16) | FlatRoPE (native 1D) | 5.68 / 2.74× / 2.59× | 3.84 / 1.98× / 1.91× |
| ORION | DFlash L4 (16) | FlatRoPE + AARL (ours) | 6.31 / 3.00× / 2.81× | 4.04 / 2.06× / 1.99× |
| ORION | EAGLE-3 (8) | FlatRoPE (native 1D) | 6.38 / 3.83× / 3.48× | 5.54 / 3.34× / 3.08× |
| ORION | EAGLE-3 (8) | FlatRoPE + AARL (ours) | 6.64 / 3.98× / 3.60× | 5.64 / 3.39× / 3.12× |

Every entry is a mean over three training seeds. One draft checkpoint per target (a single seed, with its own measured numbers) is on the [Hugging Face Hub](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA); the evaluators that reproduce the rows are in the repository (`alpamayo/scripts/python/evaluation`, `autovla/speculative_decoding`, `orion/`).

## Across hardware: Jetson AGX Thor, L40S and H100 NVL

Same drafts, same 300 off-shelf clips, same code, measured on an NVIDIA Jetson AGX Thor (122 GB unified memory, 120 W), an L40S and an H100 NVL. Acceptance is a property of the draft and barely moves across devices; the end-to-end gain depends on how much of a decision the reasoning step occupies on that device.

| Jetson AGX Thor | L40S | H100 NVL |
|---|---|---|
| ![Jetson AGX Thor: accepted tokens, reasoning speedup and end-to-end speedup for the three drafts](assets/offshelf_Thor.png) | ![L40S: the same three panels](assets/offshelf_L40S.png) | ![H100 NVL: the same three panels](assets/offshelf_H100_NVL.png) |
| Alpamayo-R1.5: 1.61 to 1.62× end-to-end, 3.2× on the reasoning step; AutoVLA: 1.61 to 1.67×. | Alpamayo-R1.5: 1.54 to 1.55× end-to-end, 3.4× on reasoning; AutoVLA: 2.06 to 2.07×. | Alpamayo-R1.5: 1.77 to 1.78× end-to-end, 3.5× on reasoning; AutoVLA: 1.96 to 2.00×. |

![End-to-end speedup of the FlatRoPE draft on the demo footage for the four targets on Jetson, L40S and H100](assets/gpu_compare_demo_flat_e2e.png)

*End-to-end speedup of the FlatRoPE draft on the demo footage itself (the decisions shown in the videos), for all four targets and three GPUs. The edge device gains as much as the data-centre GPUs on every target.*

## Why not just prune the vision tokens?

A natural alternative to FlatRoPE is to keep 3D M-RoPE and drop vision tokens from the draft's context. We tried it both at inference and during training. Pruning does reproduce the attention shift, but it removes information the draft still needs for the rare visual commitments, and acceptance falls below the unpruned FlatRoPE draft at every pruning rate.

| Accepted length vs. vision tokens dropped | Training curves under pruning |
|---|---|
| ![Accepted length versus fraction of vision tokens dropped](assets/fig_prune3d_keep_ratio.png) | ![Per-epoch accepted length for pruning at 25, 50 and 75 percent](assets/fig_prune3d_epoch_curves.png) |
| Alpamayo-R1.5, on-shelf test. Dashed lines: FlatRoPE and FlatRoPE + AARL without any pruning. | FlatRoPE (black) vs. the 3D draft unpruned, pruned at inference, and trained with pruning, at 25/50/75% of the vision tokens. |

## Code and checkpoints

```
reasoning_aware_spec_vla/
  alpamayo/    Alpamayo-R1 / R1.5 / Alpamayo-2 Edge: DFlash + EAGLE-3 drafts, FlatRoPE / 3D M-RoPE, SFT + AARL, evaluators
  autovla/     speculative_decoding/ package for the official AutoVLA repository
  orion/       DFlash / EAGLE-3 drafts, SFT + AARL and evaluators for ORION's merged LM
  demo/        per-decision runners, race-video renderer and test-off evaluators for Jetson / L40S / H100
  checkpoints/ manifests of the released drafts and the Hugging Face upload script
```

Installation and the full command sequence (target-output caching → FlatRoPE SFT → AARL → evaluation) are in the [repository README](https://github.com/cruiseresearchgroup/spec_reasoning_auto_driving#readme). Checkpoints: one FlatRoPE (+ AARL) draft per target on the [Hugging Face Hub](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA); the code downloads them automatically when the local file is missing.

| target | checkpoint (link to the file on the Hub) | draft |
|---|---|---|
| Alpamayo-R1 | [`alpamayo_r1/dflash_L4_b16_flatrope_aarl_e15_s18750.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/alpamayo_r1/dflash_L4_b16_flatrope_aarl_e15_s18750.pt) | DFlash L4, K16, FlatRoPE + AARL |
| Alpamayo-R1.5 | [`alpamayo_r15/dflash_L4_b16_flatrope_aarl_e8_s8250_offshelf.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/alpamayo_r15/dflash_L4_b16_flatrope_aarl_e8_s8250_offshelf.pt) | DFlash L4, K16, FlatRoPE + AARL |
| Alpamayo-2 Edge | [`alpamayo2_edge/dflash_L2_b16_flatrope_sft_e11.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/alpamayo2_edge/dflash_L2_b16_flatrope_sft_e11.pt) | DFlash L2, K16, FlatRoPE |
| AutoVLA | [`autovla/dflash_L3_b8_flatrope_aarl_s2500.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/autovla/dflash_L3_b8_flatrope_aarl_s2500.pt) | DFlash L3, K8, FlatRoPE + AARL |
| ORION | [`orion/dflash_L4_b16_flatrope_aarl_final.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/orion/dflash_L4_b16_flatrope_aarl_final.pt) | DFlash L4, K16, FlatRoPE + AARL |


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
