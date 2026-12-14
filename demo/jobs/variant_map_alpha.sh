#!/bin/bash
RR=/path/to/workspace/release_reproduction
case "$1:$2" in
  r1:flat)      CK=$RR/alpamayo_r1/dflash_L4_b16_flatrope_sft_final.pt;        TAG=dflash_L4_b16_flatrope_sft_final;      ROPE=1d;;
  r1:3d)        CK=$RR/alpamayo_r1/dflash_L4_b16_3Dmrope_sft_final.pt;         TAG=dflash_L4_b16_3Dmrope_sft_final;       ROPE=3d;;
  r1:aarl)      CK=$RR/alpamayo_r1/dflash_L4_b16_flatrope_aarl_G3_final.pt;    TAG=dflash_L4_b16_flatrope_aarl_G3_final;  ROPE=1d;;
  r15:flat)     CK=/path/to/workspace/runs/alpamayo15/r15_dflash_L4_b16_1d_ep30_v3excl/draft_epoch_8.pt; TAG=dflash_L4_b16_flatrope_sft_e8; ROPE=1d;;
  r15:flat16)   CK=$RR/alpamayo_r15/dflash_L4_b16_flatrope_sft_e16.pt;      TAG=dflash_L4_b16_flatrope_sft_e16;        ROPE=1d;;  # paper FlatRoPE row (AARL init epoch)
  r15:3d)       CK=$RR/alpamayo_r15/dflash_L4_b16_3Dmrope_sft_e16.pt;          TAG=dflash_L4_b16_3Dmrope_sft_e16;         ROPE=3d;;
  r15:aarl)     CK=$RR/alpamayo_r15/dflash_L4_b16_flatrope_aarl_offshelf.pt;   TAG=dflash_L4_b16_flatrope_aarl_offshelf;  ROPE=1d;;
  autovla:flat) CK=$RR/autovla/dflash_L3_b8_flatrope_sft_e8.pt;                TAG=dflash_L3_b8_flatrope_sft_e8;          ROPE=1d;;
  autovla:3d)   CK=$RR/autovla/dflash_L3_b8_3Dmrope_sft_e9.pt;                 TAG=dflash_L3_b8_3Dmrope_sft_e9;           ROPE=1d;;  # paper protocol: decoded with 1D positions
  autovla:aarl) CK=$RR/autovla/dflash_L3_b8_flatrope_aarl_s2500.pt;            TAG=dflash_L3_b8_flatrope_aarl_s2500;      ROPE=1d;;
  orion:flat)   CK=$RR/orion/dflash_L4_b16_flatrope_sft_final.pt;              TAG=dflash_L4_b16_flatrope_sft_final;      ROPE=1d;;
  orion:aarl)   CK=$RR/orion/dflash_L4_b16_flatrope_aarl_final.pt;             TAG=dflash_L4_b16_flatrope_aarl_final;     ROPE=1d;;
  *) echo "unknown variant $1:$2"; return 2;;
esac
