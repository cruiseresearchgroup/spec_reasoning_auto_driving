# Reasoning-aware Speculative Decoding for Efficient Vision-Language-Action Models in Autonomous Driving

**FlatRoPE + Action-aware RL:** a *routine reasoner* that reads the trajectory history and a *deliberative reasoner* that reads the scene, cooperating through speculative decoding.

Anonymous authors · paper under double-blind review (ICLR 2027)

[Code](../README.md) · [Checkpoints](../checkpoints/README.md) · [Watch](#watch-autoregressive-vs-ours-in-real-time) · [Demo videos](#demo-the-same-scene-autoregressive-vs-speculative-on-three-gpus) · [Results](#main-results-test-off-split-l40s-k--16-unless-noted) · [Jetson / H100](#across-hardware-jetson-agx-thor-vs-h100-nvl)

![Overview: chain-of-causation reasoning split into a routine reasoner attending to the trajectory history and a deliberative reasoner attending to the camera views](assets/autonomous_driving_hook.png)

*Chain-of-causation reasoning in a driving VLA has two kinds of tokens: routine continuation that follows from the ego-trajectory history, and rare commitments that need fresh visual evidence. We route the first to a small draft and the second to the unmodified VLA, using speculative decoding as the template for how the two cooperate.*

## Watch: autoregressive vs. ours, in real time

[![Alpamayo-R1.5 on an H100 NVL: autoregressive (top) vs. our speculative decoding (bottom), token stream, stopwatches and course progress](assets/posters/hero_r15_h100_preview.gif)](assets/videos/hero_r15_h100.mp4)

*Alpamayo-R1.5 (10B) on an H100 NVL, everything in real time. The top lane decodes its reasoning one token per forward pass; the bottom lane verifies our FlatRoPE draft and lands a whole block per step (a red flash marks a rejected draft token). Stopwatches show the measured time of each lane; the yellow line in the inset is the predicted trajectory. Over these 16 decisions (keep lane, turn right at the intersection, adapt speed for the curve) the reasoning step drops from 0.19 s to 0.05 s (4.0×) and a decision from 0.67 s to 0.52 s, with identical reasoning text on all 16. Click for the MP4.*

[![Alpamayo-R1.5 on a Jetson AGX Thor: the same race, thinking shown at 2× speed](assets/posters/hero_r15_thor_preview.gif)](assets/videos/hero_r15_thor.mp4)

*The same drive on an NVIDIA Jetson AGX Thor (120 W). Thinking phases are shown at 2× speed, driving at real speed; the stopwatches still show measured time. Reasoning 0.81 s → 0.24 s per decision (3.4×), a decision 3.1 s → 2.5 s over 12 decisions. Both lanes are charged the same camera-encoding and trajectory-head time, so only the reasoning differs.*

## Abstract

Modern Vision-Language-Action (VLA) planners for autonomous driving emit a chain-of-causation (CoC) reasoning step *before* producing a trajectory. The reasoning is autoregressive and dominates inference latency, while the trajectory head is parallel and cheap. Latency is an operational constraint in autonomous driving, so accelerating the reasoning step is the central problem we address. We observe that CoC reasoning has two qualitatively different needs: most tokens continue routine setup that follows naturally from the ego-trajectory history, and a small fraction encode commitments that require fresh visual evidence about an unexpected situation. We split this reasoning into two specialized paths: a *routine reasoner* that handles the predictable continuation by attending to trajectory history, and a *deliberative reasoner* (the unmodified VLA target) that handles novel cases by attending to current visual evidence, using the speculative decoding framework as the architectural template for how the two paths cooperate. Unlike standard speculative decoding, our routine reasoner is not a smaller replica of the target; the two reasoners are deliberately specialized to read different parts of the prompt. We propose two techniques to realize this. First, we introduce **FlatRoPE**, a 1D rotary positional embedding in the draft that breaks the rotational symmetry of the target's 3D M-RoPE, redirecting attention away from visual tokens and onto trajectory-history tokens. Second, we introduce **Action-aware RL (AARL)**, a post-training stage that uses an action-quality reward together with a static-reference KL anchor. Together, our two-reasoner system reduces the reasoning-step running time significantly across four open driving VLA baselines: Alpamayo-R1, Alpamayo-R1.5, AutoVLA and ORION.

## Demo: the same scene, autoregressive vs. speculative, on three GPUs

Each video replays one driving scene twice in lock-step. The top row is the unmodified VLA decoding its reasoning token by token; the bottom row is the same VLA verifying our draft. Every decision uses the measured wall-clock latency of that GPU (prefill + reasoning + trajectory head), so the car that moves first is the faster system. The predicted trajectory is drawn on a bird's-eye inset next to the ground-truth path; the output text is identical in both rows by construction of speculative decoding. The GIFs are 8-second previews; click a preview to open the full clip (MP4, 6 to 10 MB each).

### Alpamayo-R1 · FlatRoPE draft · Jetson AGX Thor / L40S / H100 NVL

[![Alpamayo-R1 race, three GPUs](assets/posters/r1_flatrope_c4fc875e_3gpu_preview.gif)](assets/videos/r1_flatrope_c4fc875e_3gpu.mp4)

370 decisions over 10 scenes: 3.35 → 2.35 s per decision on the Jetson (1.43×), 1.10 → 0.79 s on L40S (1.39×), 0.75 → 0.52 s on H100 (1.44×); 8 of 16 draft tokens accepted per step on every GPU.

### Alpamayo-R1.5 · FlatRoPE draft · Jetson / L40S / H100

[![Alpamayo-R1.5 race, three GPUs](assets/posters/r15_flatrope_c4fc875e_3gpu_preview.gif)](assets/videos/r15_flatrope_c4fc875e_3gpu.mp4)

3.18 → 2.24 s (1.42×), 1.05 → 0.77 s (1.37×), 0.70 → 0.49 s (1.45×); 8.9 of 16 accepted.

### Alpamayo-R1.5 · FlatRoPE + AARL · Jetson / H100

[![Alpamayo-R1.5 with the AARL draft](assets/posters/r15_aarl_c4fc875e_2gpu_preview.gif)](assets/videos/r15_aarl_c4fc875e_2gpu.mp4)

The AARL draft on the same scene (appendix variant run).

### AutoVLA · FlatRoPE + AARL · Jetson / H100

[![AutoVLA race](assets/posters/autovla_aarl_nuplan_1006_2gpu_preview.gif)](assets/videos/autovla_aarl_nuplan_1006_2gpu.mp4)

nuPlan-test scene, 2 Hz decisions with long chain-of-thought (about 330 tokens): 13.5 → 9.1 s on the Jetson (1.48×), 7.4 → 4.1 s on H100 (1.78×).

### ORION · FlatRoPE + AARL · Jetson / H100

[![ORION race](assets/posters/orion_aarl_route979_2gpu_preview.gif)](assets/videos/orion_aarl_route979_2gpu.mp4)

Bench2Drive clip, three CoT rounds per decision: 15.9 → 9.0 s on the Jetson (1.77×), 3.0 → 1.7 s on H100 (1.81×).

Compressed copies for the page; the full-quality set (170 videos: every scene × GPU × draft, plus Jetson+L40S+H100 grids) ships with the checkpoints. Rendered by `demo/code/render_demo_race.py` from the per-decision measurements in `demo/out`.

## Method in one paragraph

**FlatRoPE.** The target encodes its prompt with 3D M-RoPE: neighbouring vision patches get near-identical rotations, so a draft that copies the target's positions spreads its attention over a redundant block of visual keys. FlatRoPE gives the draft plain 1D rotary positions instead. The rotational symmetry of the patch grid is broken, the vision block stops acting as one big attractor, and the attention budget moves to the trajectory-history tokens, which is exactly what the routine part of the reasoning depends on. The change is one flag at training time and one position tensor at inference; the target is untouched and the output stays identical to greedy decoding.

**Action-aware RL (AARL).** Supervised distillation only teaches the draft to imitate tokens. AARL post-trains it where it matters: at the blocks the target rejected. For each such block we sample K continuations from the draft, score each by the quality of the *action* the target's trajectory head produces from it plus token agreement, form GRPO advantages, and anchor the policy with a KL term to the frozen SFT draft. The acceptance length rises without touching the target, and the gain carries over from in-distribution to the official held-out splits.

## Main results (test-off split, L40S, K = 16 unless noted)

Accepted draft tokens per verify step and end-to-end speedup (prefill + reasoning + trajectory head, batch 1, greedy, bf16). Speculative decoding leaves the output unchanged, so acceptance length is the quality axis and speedup the latency axis.

Numbers as in Table 1 of the paper: accepted length L per verification step, reasoning speedup and end-to-end speedup
over the target's own autoregressive decoding, on the on-shelf (held-out clips of the training distribution) and off-shelf
(official evaluation split) tests; L40S unless stated.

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

Numbers reproduce from the released checkpoints with the evaluators in `alpamayo/scripts/python/evaluation`, `autovla/speculative_decoding/eval_e2e_speedup_cp.py` and `orion/eval_orion_spec_e2e.py`; see `checkpoints/README.md` for the file behind each cell.

## Across hardware: Jetson AGX Thor, L40S and H100 NVL

Same drafts, same 300 test-off clips, same code (transformers 4.57, SDPA attention), measured on an NVIDIA Jetson AGX Thor (122 GB unified memory, 120 W), an L40S and an H100 NVL. Acceptance is a property of the draft and is pooled over the three GPUs; speedups are per GPU against a pooled autoregressive baseline. Bars are 3D M-RoPE → FlatRoPE → FlatRoPE + AARL; y-axes are zoomed and do not start at zero.

| Jetson AGX Thor | L40S | H100 NVL |
|---|---|---|
| ![Jetson AGX Thor: accepted tokens, reasoning speedup and end-to-end speedup for the three drafts](assets/offshelf_Thor.png) | ![L40S: the same three panels](assets/offshelf_L40S.png) | ![H100 NVL: the same three panels](assets/offshelf_H100_NVL.png) |
| Alpamayo-R1.5: 1.61 to 1.62× end-to-end, 3.2× on the reasoning step; AutoVLA: 1.61 to 1.67×. | Alpamayo-R1.5: 1.54 to 1.55× end-to-end, 3.4× on reasoning; AutoVLA: 2.06 to 2.07×. | Alpamayo-R1.5: 1.77 to 1.78× end-to-end, 3.5× on reasoning; AutoVLA: 2.02×. |

![End-to-end speedup of the FlatRoPE draft on the demo footage for the four targets on Jetson, L40S and H100](assets/gpu_compare_demo_flat_e2e.png)

*End-to-end speedup of the FlatRoPE draft on the demo footage itself (the decisions shown in the videos), for all four targets and three GPUs. The edge device gains as much as the data-centre GPUs on the Alpamayo models because prefill, which speculative decoding does not touch, takes a similar share of the latency on each.*

## Why not just prune the vision tokens?

A natural alternative to FlatRoPE is to keep 3D M-RoPE and drop vision tokens from the draft's context. We tried it both at inference and during training. Pruning does reproduce the attention shift, but not the gain: the 3D draft is pruning-robust down to 50% of its vision tokens and loses beyond that, and training it under pruning never brings it above the FlatRoPE draft.

| Accepted length vs. vision tokens dropped | Training curves under pruning |
|---|---|
| ![Accepted length versus fraction of vision tokens dropped](assets/fig_prune3d_keep_ratio.png) | ![Per-epoch accepted length for pruning at 25, 50 and 75 percent](assets/fig_prune3d_epoch_curves.png) |
| Alpamayo-R1.5, test-on. Dashed lines: FlatRoPE and FlatRoPE + AARL without any pruning. | FlatRoPE (black) vs. the 3D draft unpruned, pruned at inference, and trained with pruning, at 25/50/75% of the vision tokens dropped. |

## Code and checkpoints

```
spec_vla_release/
  alpamayo/    Alpamayo-R1 / R1.5 (fork of NVlabs/alpamayo): DFlash + EAGLE-3 drafts, FlatRoPE / 3D M-RoPE, SFT + AARL, evaluators
  autovla/     speculative_decoding/ package for the official AutoVLA repository
  orion/       DFlash / EAGLE-3 drafts, SFT + AARL and evaluators for ORION's merged LM
  demo/        per-decision runners, race-video renderer, test-off evaluators and figure scripts for Jetson / L40S / H100
  checkpoints/ 30 released drafts (28 GB), md5 manifests, table-row mapping
```

See the [README](../README.md) for installation and the full command sequence (target-output caching → FlatRoPE SFT → AARL → evaluation).

## Citation

```bibtex
@inproceedings{anonymous2027reasoningaware,
  title     = {Reasoning-aware Speculative Decoding for Efficient Vision-Language-Action Models in Autonomous Driving},
  author    = {Anonymous},
  booktitle = {Under review},
  year      = {2027}
}
```

Targets: Alpamayo-R1 / Alpamayo-1.5 (NVIDIA), AutoVLA (UCLA Mobility Lab), ORION. Our code is Apache-2.0; third-party licences apply to the target models and repositories.
