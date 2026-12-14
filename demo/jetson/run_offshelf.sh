#!/bin/bash
T=$1; V=$2; shift 2
cd /path/to/demo; mkdir -p results_offshelf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PROCESSOR_PATH=/path/to/demo/models/Qwen3-VL-2B-Instruct VLM_PATH=/path/to/demo/models/Qwen3-VL-8B-Instruct
PY=/path/to/home/envs/spec/bin/python; C=/path/to/demo/code
source /path/to/demo/variant_map.sh "$T" "$V" || exit 2
J=results_offshelf/${T}_${V}_Thor.json; L=results_offshelf/${T}_${V}_Thor.log
echo "=== OFFSHELF $T $V $(date) ck=$CK" | tee -a $L
case $T in
  r1)  X=""; [ "$ROPE" = 3d ] && X="--use_mrope3d_draft"
       PYTHONPATH=$C/alpamayo_r1_src:$C/dflash_src $PY $C/offshelf/eval_offshelf_r1.py --target_path models/Alpamayo-R1-10B \
         --draft_path $CK --clips_dir data/alpamayo_clips_offshelf --uuids_file data/alpamayo_clips_offshelf/test_offshelf_uuids.json \
         --offset 0 --num_clips 1000 --num_draft_layers 4 --block_size 16 --num_target_features 5 $X --output_json $J "$@" 2>&1 | tee -a $L;;
  r15) PYTHONPATH=$C/alpamayo15_src:$C/alpamayo_r1_src:$C/dflash_src $PY $C/offshelf/eval_offshelf_r15.py --target_path models/Alpamayo-1.5-10B \
         --clips_dir data/target_coc_outputs_alpamayo15_offshelf --num_clips 1000 --offset 0 --max_new_tokens 64 --num_target_features 5 \
         --draft $TAG:$CK:4:16:$ROPE --output_json $J "$@" 2>&1 | tee -a $L;;
  autovla) $PY $C/offshelf/eval_offshelf_autovla.py --code_root $C --base_model models/Qwen2.5-VL-3B-Instruct --ckpt models/AutoVLA_PDMS_89.ckpt \
         --draft_path $CK --draft_tag $TAG --data_dir data/autovla_target_outputs_nuplan_test --out_json $J "$@" 2>&1 | tee -a $L;;
  orion) PYTHONPATH=$C/orion_src $PY $C/offshelf/eval_offshelf_orion.py --orion_llm models/orion_lm_llama_fp16 --data_dir data/orion_splits_test_off \
         --draft_ckpt $CK --num_draft_layers 4 --block_size 16 --num_clips 300 --skip_first 0 --rounds all "$@" 2>&1 | tee -a $L;;
esac
echo "OFFSHELF_EXIT $T $V rc=${PIPESTATUS[0]} $(date)" | tee -a $L
