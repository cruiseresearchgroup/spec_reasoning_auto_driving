#!/bin/bash
T=$1; V=$2; shift 2
cd /path/to/demo
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PROCESSOR_PATH=/path/to/demo/models/Qwen3-VL-2B-Instruct VLM_PATH=/path/to/demo/models/Qwen3-VL-8B-Instruct  # R1 config builds its processor from VLM_PATH (offline)
PY=/path/to/home/envs/spec/bin/python
source /path/to/demo/variant_map.sh "$T" "$V" || exit 2
OUT=out/${T}_${V}/Thor
case $T in
  r1)  $PY code/run_demo_alpamayo.py --target r1 --code_root code --pack_dir packs/r1_batch10_full --out_dir $OUT \
         --target_path models/Alpamayo-R1-10B --draft_path $CK --draft_tag $TAG --rope $ROPE --processor_path $PROCESSOR_PATH \
         --vlm_path /path/to/demo/models/Qwen3-VL-8B-Instruct --scenes c4e45f1a c4fc875e c5237dc0 "$@";;
  r15) $PY code/run_demo_alpamayo.py --target r15 --code_root code --pack_dir packs/r1_batch10_full --out_dir $OUT \
         --target_path models/Alpamayo-1.5-10B --draft_path $CK --draft_tag $TAG --rope $ROPE --processor_path $PROCESSOR_PATH \
         --vlm_path /path/to/demo/models/Cosmos-Reason2-8B --scenes c4e45f1a c4fc875e c5237dc0 "$@";;
  autovla) $PY code/run_demo_autovla.py --code_root code --pack_dir packs/autovla/nuplan_1006_veh52_102 --out_dir $OUT \
         --base_model models/Qwen2.5-VL-3B-Instruct --ckpt models/AutoVLA_PDMS_89.ckpt --draft_path $CK --draft_tag $TAG "$@";;
  orion) $PY code/run_demo_orion.py --code_root code --pack_dir packs/orion/VanillaNonSignalizedTurnEncounterStopsign_Town12_Route979_Weather9 \
         --out_dir $OUT --lm_path models/orion_lm_llama_fp16 --draft_path $CK --draft_tag $TAG "$@";;
esac
echo "VARIANT_EXIT $T $V rc=$? $(date)"
