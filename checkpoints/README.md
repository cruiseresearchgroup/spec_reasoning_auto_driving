# Released draft checkpoints

One file per main-table row (DFlash and EAGLE-3 drafts for Alpamayo-R1, Alpamayo-R1.5, AutoVLA, ORION; FlatRoPE SFT, FlatRoPE + AARL,
3D M-RoPE SFT). Total 28 GB; one checkpoint per target model is public on the [Hugging Face Hub](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA) (see `HF_SELECTION.txt`); in the tables below the file name of each of these is a link to the file on the Hub. The loaders download them on demand: when a path of the form `checkpoints/<target>/<file>.pt` does not exist locally, `resolve_checkpoint` (`hf_ckpt.py`) fetches `<target>/<file>.pt` from the Hub into that location (set `SPEC_VLA_HF_REPO` to use another repository). The remaining files (no link) are distributed separately and
unpack into this folder as `checkpoints/<target>/<file>.pt`. `MANIFEST_*.tsv` carry the md5 of every file; verify with `md5sum -c`.
The target models are not included: Alpamayo-R1-10B / Alpamayo-1.5-10B (HuggingFace, NVIDIA), AutoVLA_PDMS_89.ckpt (UCLA), ORION (Orion.pth).

**Formats.** DFlash SFT files: `{state_dict, mask_token_id, num_draft_layers, block_size, ...}`; AARL files wrap the same under
`state_dict` (loaders unwrap it; check `missing=0` in the load log). EAGLE-3 files are the EAGLE-3 trainer format.
`load_draft_checkpoint` in `alpamayo/src/alpamayo_r1/models/dflash_draft.py` handles both DFlash layouts.

**Numbers.** Table 1 of the paper reports the mean over three training seeds for every row; the files here are single
seeds and the numbers in this table are the values measured for each file (test-on / test-off accepted tokens per
verification step, L40S). The R1 and R1.5 DFlash L4 rows follow the paper's best-epoch convention (R1: epoch 15 of the 22k-clip SFT and AARL from it;
R1.5: epoch 8 of the 30-epoch SFT and AARL from it with G = 32 rollouts and Nc = 5).

| file | size (MB) | table row | md5 |
|---|---|---|---|
| `alpamayo_r1/dflash_L4_b16_3Dmrope_sft_e15.pt` | 1711 | R1 DFlash 3D M-RoPE K16 epoch 15 (on 4.84 / off 5.36) | `c546ba149895ee66bad46a027e9265a0` |
| `alpamayo_r1/dflash_L4_b16_flatrope_sft_e15.pt` | 1711 | R1 DFlash FlatRoPE K16 epoch 15 (on 5.06 / off 5.31; AARL init) | `33b86b53180df9e492852f5b91c92ede` |
| [`alpamayo_r1/dflash_L4_b16_flatrope_aarl_e15_s18750.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/alpamayo_r1/dflash_L4_b16_flatrope_aarl_e15_s18750.pt) | 1711 | R1 DFlash FlatRoPE+AARL K16 (on 5.03 / off 5.38; step 18750) | `08eeb4f6ed804adb12f3824d28a08274` |
| `alpamayo_r1/eagle3_3Dmrope_sft_final.pt` | 537 | R1 EAGLE-3 3D M-RoPE K16 (22k draft; off 7.74, on 7.03 three-split) | `6828582f5cb3d25428744b01df00f3b7` |
| `alpamayo_r1/eagle3_flatrope_aarl_E3_s500.pt` | 537 | R1 EAGLE-3 FlatRoPE+AARL K16 on-shelf 7.03 three-split (E3 s500) | `1ec0f8ab21ff58e0527a17d49cc0e626` |
| `alpamayo_r1/eagle3_flatrope_aarl_E6_s1000.pt` | 537 | R1 EAGLE-3 FlatRoPE+AARL K16 off-shelf 7.81 (E6 s1000) | `0e574e3a71a95ed6b0c10eb53a7d0639` |
| `alpamayo_r1/eagle3_flatrope_aarl_F1_s1000.pt` | 537 | R1 EAGLE-3 FlatRoPE+AARL K16 (F1 s1000, October row) | `554b8ed381598fea5619583f6a53ce51` |
| `alpamayo_r1/eagle3_flatrope_sft_final.pt` | 537 | R1 EAGLE-3 FlatRoPE K16 (22k draft; off 7.79, on 6.92 three-split) | `994a5602af50c11269c46687dc21acff` |
| `alpamayo_r15/dflash_L2_b8_fdrecipe_ctx8_aarl_offshelf.pt` | 940 | R1.5 FlashDrive-recipe+AARL K8 off-shelf 3.51 (s1250) | `39567dcb4e2955c951cd0f610a98c032` |
| `alpamayo_r15/dflash_L2_b8_fdrecipe_ctx8_aarl_onshelf.pt` | 940 | R1.5 FlashDrive-recipe+AARL K8 on-shelf 3.31 (s4500) | `f5e9f3b9fa1714b368103d15d41f496a` |
| `alpamayo_r15/dflash_L2_b8_fdrecipe_ctx8_flatrope_sft_e8.pt` | 940 | R1.5 DFlash L2 FlashDrive-recipe K8 (on 3.24 / off 3.46) | `8fa4d3cb99b7c3970aac469f12341243` |
| `alpamayo_r15/dflash_L2_b8_fullctx_flatrope_sft_e4.pt` | 940 | R1.5 DFlash L2 full-context K8 on-shelf 3.26 | `618233dfcd2ad57c005b42de0a60fcd1` |
| `alpamayo_r15/dflash_L2_b8_fullctx_flatrope_sft_e5.pt` | 940 | R1.5 DFlash L2 full-context K8 off-shelf 3.53 | `e77a7aea1af7875ed672fefbffcb0aad` |
| `alpamayo_r15/dflash_L4_b16_3Dmrope_sft_e8.pt` | 1711 | R1.5 DFlash 3D M-RoPE K16 epoch 8 (on 5.63 / off 6.56) | `f0e05a80fc1190e2fda074b39f9436cd` |
| `alpamayo_r15/dflash_L4_b16_flatrope_sft_e8.pt` | 1711 | R1.5 DFlash FlatRoPE K16 epoch 8 (on 5.80 / off 6.62; AARL init) | `dbe8e74f651e536e3eab76ad677ebb6f` |
| `alpamayo_r15/dflash_L4_b16_flatrope_aarl_e8_s1750_onshelf.pt` | 1711 | R1.5 DFlash FlatRoPE+AARL K16 on-shelf 5.86 (G=32, Nc=5, step 1750) | `0d06e593ce62cc2910bcd173c5875251` |
| [`alpamayo_r15/dflash_L4_b16_flatrope_aarl_e8_s8250_offshelf.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/alpamayo_r15/dflash_L4_b16_flatrope_aarl_e8_s8250_offshelf.pt) | 1711 | R1.5 DFlash FlatRoPE+AARL K16 off-shelf 6.66 (G=32, Nc=5, step 8250) | `f4561b4ee9d9cea0460ad3066e936581` |
| `alpamayo_r15/eagle3_3Dmrope_sft_e16.pt` | 537 | R1.5 EAGLE-3 3D M-RoPE K16/K8 (on 7.29/5.46, off 8.59/6.02) | `38d43f6ee7a71a7971a83aed28bbafd7` |
| `alpamayo_r15/eagle3_flatrope_aarl_offshelf.pt` | 537 | R1.5 EAGLE-3 FlatRoPE+AARL K16 off-shelf 8.91 (nofilt s750) | `94777ddff17cc9760290c344ecb6d458` |
| `alpamayo_r15/eagle3_flatrope_aarl_onshelf.pt` | 537 | R1.5 EAGLE-3 FlatRoPE+AARL K16 on-shelf 7.92 (f1 s5750) | `0008feedb11e2d3173ebfb4c82da2428` |
| `alpamayo_r15/eagle3_flatrope_sft_s85000.pt` | 537 | R1.5 EAGLE-3 FlatRoPE K16/K8 (on 7.69/5.55, off 8.72/5.97) | `ee844f03e834353cfb13bff42422ba02` |
| `autovla/dflash_L3_b8_3Dmrope_sft_e9.pt` | 488 | AutoVLA DFlash 3D M-RoPE K8 (on 2.99 / off 2.66) | `4556f47f9a06ae2aa111a8edf087106c` |
| `autovla/dflash_L3_b8_flatrope_aarl_s1750.pt` | 488 | AutoVLA DFlash FlatRoPE+AARL K8 on-shelf 3.07 (s1750) | `3282c9b27c86a5c1f9ebcacf0308bf0d` |
| [`autovla/dflash_L3_b8_flatrope_aarl_s2500.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/autovla/dflash_L3_b8_flatrope_aarl_s2500.pt) | 488 | AutoVLA DFlash FlatRoPE+AARL K8 (s2500, paper row; off 2.74) | `bbb4c37ec68222c4a9b59471dd2c0f7d` |
| `autovla/dflash_L3_b8_flatrope_sft_e8.pt` | 488 | AutoVLA DFlash FlatRoPE K8 (on 3.07 / off 2.73) | `eeb9bb9ef365c4b6f508a7a59ddfc92f` |
| [`orion/dflash_L4_b16_flatrope_aarl_final.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/orion/dflash_L4_b16_flatrope_aarl_final.pt) | 1787 | ORION DFlash FlatRoPE+AARL K16 (on 6.31 / off 4.04) | `3a3f504f70559570b96ca3f5be929b24` |
| `orion/dflash_L4_b16_flatrope_sft_final.pt` | 1787 | ORION DFlash FlatRoPE K16 (on 5.68 / off 3.84) | `7bc488f8bc938df726d24e3fb51caff6` |
| `orion/eagle3_flatrope_aarl_s16500.pt` | 606 | ORION EAGLE-3 FlatRoPE+AARL K8 (TF on 6.48 / off 6.12) | `fef299191e1fa7bd3431148da3f9ab61` |
| `orion/eagle3_flatrope_sft_final.pt` | 606 | ORION EAGLE-3 FlatRoPE K8 (TF on 6.38 / off 6.07) | `26755292d8ace893cdde9dd4041253a7` |

See `README_release_reproduction.md` for the per-row numbers these files reproduce (L40S, test-on / test-off).

### Alpamayo-2 Edge (added 2026-12-15)

Same DFlash SFT format (`load_draft_checkpoint` in `alpamayo/src/alpamayo_r1/models/dflash_draft_cosmos3.py`). Target: `nvidia/Alpamayo2-Edge` (HuggingFace, not included).

| file | size (MB) | table row | md5 |
|---|---|---|---|
| [`alpamayo2_edge/dflash_L2_b16_flatrope_sft_e11.pt`](https://huggingface.co/CRUISEResearchGroup/ReasonSpec-VLA/blob/main/alpamayo2_edge/dflash_L2_b16_flatrope_sft_e11.pt) | 304 | Alpamayo-2 Edge DFlash L2 FlatRoPE K16 epoch 11 (val 5.98 / test 5.64 / off 6.00 on reasoning clips) | `104dbc8ea66b2eec0281b3f0f4fd64e1` |
| `alpamayo2_edge/dflash_L2_b16_3Dmrope_sft_e5.pt` | 304 | Alpamayo-2 Edge DFlash L2 3D M-RoPE K16 epoch 5 (test 5.37 / off 5.70 on reasoning clips) | `88639d68b15617330d85819b841da2cc` |
