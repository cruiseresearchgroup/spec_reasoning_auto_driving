#!/bin/bash
cd /path/to/demo
until grep -q CHAIN_ORION_REDO_DONE logs/chain_orion_redo.log 2>/dev/null; do sleep 60; done
until [ -f ckpts/r15_dflash_L4_b16_flatrope_sft_e16.pt ] && [ "$(stat -c %s ckpts/r15_dflash_L4_b16_flatrope_sft_e16.pt)" -gt 1700000000 ]; do sleep 60; done
~/demo/run_offshelf.sh r15 flat16 > /dev/null 2>&1; echo "OFFSHELF_DONE r15 flat16 $(date)"; echo "CHAIN_FLAT16_DONE $(date)"
