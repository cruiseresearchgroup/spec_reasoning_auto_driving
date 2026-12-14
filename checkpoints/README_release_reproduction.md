# Release checkpoints behind the main table (TABLE_main_twopart_2026-11-10)

Folder: `/path/to/workspace/release_reproduction/` (cluster NFS). One file per table row and split;
`MANIFEST_clusterA.tsv` and `MANIFEST_clusterB.tsv` give source path, table row and md5 of every file.
All drafts are speculative-decoding drafters for the frozen target; the target weights are not included.

## Alpamayo-R1.5 (`alpamayo_r15/`) — evaluated on cluster L40S, 176 on-shelf / 300 off-shelf clips
| file | row | K | on-shelf L / reasoning / e2e | off-shelf |
|---|---|---|---|---|
| dflash_L4_b16_3Dmrope_sft_e16.pt | DFlash, 3D M-RoPE | 16 | 5.46 / 3.58x / 1.51x | 6.39 / 4.34x / 1.55x |
| dflash_L4_b16_flatrope_sft_e16.pt | DFlash, FlatRoPE (AARL init) | 16 | 5.58 / 3.73x / 1.52x | 6.48 / 4.51x / 1.56x |
| dflash_L4_b16_flatrope_aarl_onshelf.pt | DFlash, FlatRoPE + AARL (lr1e5ep2 s16750) | 16 | 5.67 / 3.80x / 1.53x | — |
| dflash_L4_b16_flatrope_aarl_offshelf.pt | DFlash, FlatRoPE + AARL (kl0 final) | 16 | — | 6.50 / 4.56x / 1.56x |
| dflash_L2_b8_fullctx_flatrope_sft_e4.pt / _e5.pt | DFlash L2, full context | 8 | e4: 3.26 / 2.34x / 1.36x | e5: 3.53 / 2.58x / 1.38x |
| dflash_L2_b8_fdrecipe_ctx8_flatrope_sft_e8.pt | DFlash L2, FlashDrive recipe (ctx 8, layers 24,30,31,32,34) | 8 | 3.24 / 2.37x / 1.37x | 3.46 / 2.58x / 1.39x |
| dflash_L2_b8_fdrecipe_ctx8_aarl_onshelf.pt (s4500) / _offshelf.pt (s1250) | FlashDrive recipe + AARL | 8 | 3.31 / 2.44x / 1.38x | 3.51 / 2.64x / 1.39x |
| eagle3_3Dmrope_sft_e16.pt | EAGLE-3, 3D M-RoPE | 16 / 8 | 7.29 / 1.80x / 1.30x ; 5.46 / 1.79x / 1.29x | 8.59 / 2.13x / 1.37x ; 6.02 / 1.98x / 1.33x |
| eagle3_flatrope_sft_s85000.pt | EAGLE-3, FlatRoPE (AARL init) | 16 / 8 | 7.69 / 1.90x / 1.32x ; 5.55 / 1.82x / 1.30x | 8.72 / 2.17x / 1.37x ; 5.97 / 1.96x / 1.33x |
| eagle3_flatrope_aarl_onshelf.pt (f1 s5750) / _offshelf.pt (nofilt s750) | EAGLE-3, FlatRoPE + AARL | 16 | 7.92 / 1.96x / 1.34x | 8.91 / 2.20x / 1.38x |

The released FlashDrive drafter row is the public `z-lab/Alpamayo-1.5-10B-DFlash` (local copy `models/flashdrive/`), not ours.

## ORION (`orion/`) — merged ORION LM (`models/orion/orion_lm_merged_fp16`), cluster L40S
| file | row | K | on-shelf | off-shelf |
|---|---|---|---|---|
| dflash_L4_b16_flatrope_sft_final.pt | DFlash FlatRoPE | 16 | 5.68 / 2.74x / 2.59x | 3.84 / 1.98x / 1.91x |
| dflash_L4_b16_flatrope_aarl_final.pt | DFlash FlatRoPE + AARL (lr1e5 final) | 16 | 6.31 / 3.00x / 2.81x | 4.04 / 2.06x / 1.99x |
| eagle3_flatrope_sft_final.pt | EAGLE-3 FlatRoPE | 8 | TF 6.38/7 | TF 6.07/7 |
| eagle3_flatrope_aarl_s16500.pt | EAGLE-3 FlatRoPE + AARL (textonly s16500) | 8 | TF 6.48/7 | TF 6.12/7 |

## Alpamayo-R1 (`alpamayo_r1/`) — HPC 22k-clip drafts (`path_a/runs/`), three-split L40S evaluation
| file | row | three-split on / off |
|---|---|---|
| dflash_L4_b16_3Dmrope_sft_final.pt | DFlash 3D M-RoPE | 4.73 / 5.40 |
| dflash_L4_b16_flatrope_sft_final.pt | DFlash FlatRoPE (AARL init) | 4.95 / 5.27 |
| dflash_L4_b16_flatrope_aarl_G3_s2500.pt / _G3_final.pt | DFlash FlatRoPE + AARL | 4.95 (s2500) / 5.27 (final) |
| eagle3_3Dmrope_sft_final.pt | EAGLE-3 3D M-RoPE | 7.03 / 7.74 |
| eagle3_flatrope_sft_final.pt | EAGLE-3 FlatRoPE (AARL init) | 6.92 / 7.79 |
| eagle3_flatrope_aarl_E3_s500.pt / _E6_s1000.pt / _F1_s1000.pt | EAGLE-3 FlatRoPE + AARL | 7.03 (E3 s500) / 7.81 (E6 s1000); F1 s1000 = October row |

NOTE: the table's R1 on-shelf cells (7.33/7.41/7.43, 4.75/4.95/4.98 with H100 speedups) are the paper's
gpu-server-era 14k-clip drafts; their EAGLE-3 checkpoints are not on HPC (RESULTS_three_split caveat 5).
The files here are the 22k drafts that produced every R1 off-shelf cell.

## AutoVLA (`autovla/`) — `backup_20260730` on HPC
| file | row | on / off |
|---|---|---|
| dflash_L3_b8_3Dmrope_sft_e9.pt | DFlash 3D M-RoPE (decoded with 1D positions, paper protocol) | 2.99 / 2.66 |
| dflash_L3_b8_flatrope_sft_e8.pt | DFlash FlatRoPE (AARL init) | 3.07 / 2.73 |
| dflash_L3_b8_flatrope_aarl_s1750.pt / _s2500.pt | DFlash FlatRoPE + AARL | 3.07 (s1750) / 2.74 (any step; s2500 = paper row) |

## Format notes
- DFlash SFT checkpoints: plain state dict + meta (layers/block/rope; FlashDrive-recipe files also carry
  `target_layer_ids` and `context_len`). DFlash AARL checkpoints are wrapped as `{state_dict: ...}`
  (`load_draft_checkpoint` unwraps it; verify `missing=0` in the load log).
- EAGLE-3 checkpoints are the EAGLE-3 trainer format; evaluate with `eval_eagle3_spec_alpamayo15.py --gamma 15|7`.
- Evaluators: `code/alpamayo_repo/scripts/python/evaluation/eval_spec_alpamayo15.py` (R1.5 DFlash, `--draft NAME:CKPT:LAYERS:BLOCK:1d|3d|ctx`),
  `eval_eagle3_spec_alpamayo15.py` (R1.5 EAGLE-3), `eval_orion_spec_e2e.py` / `eval_orion_eagle3_accept.py` (ORION),
  HPC `scripts/hpc/split_eval/run_split_eval.sh` (R1), `autovla_split/run_autovla_eval.sh` (AutoVLA).
