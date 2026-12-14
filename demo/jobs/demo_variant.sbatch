#!/bin/bash
#SBATCH --account=cruise
#SBATCH --partition=general
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=01:55:00
#SBATCH --output=/path/to/workspace/demo/logs/%x.%j.log
ROOT=/path/to/workspace; D=$ROOT/demo
source $ROOT/miniforge3/etc/profile.d/conda.sh; conda activate $ROOT/envs/alpamayo15
export OPENBLAS_CORETYPE=SkylakeX OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME=$ROOT/hf_cache TMPDIR=$ROOT/tmp PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PROCESSOR_PATH=$ROOT/models/Qwen3-VL-2B-Instruct VLM_PATH=${VLM_PATH:-Qwen/Qwen3-VL-8B-Instruct}
TARGETS=${TARGETS:-${TARGET:?}}; VARIANTS=${VARIANTS:-"3d aarl"}
echo "=== SLURM $(hostname) $(date) job=$SLURM_JOB_ID name=$SLURM_JOB_NAME TARGETS=$TARGETS VARIANTS=$VARIANTS ==="; nvidia-smi -L
GPUTAG=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/NVIDIA //; s/ /_/g')
for TARGET in $TARGETS; do for V in $VARIANTS; do
  source $D/variant_map_alpha.sh $TARGET $V || continue
  OUT=$D/out/${TARGET}_${V}/$GPUTAG; echo "--- $TARGET $V ck=$CK -> $OUT $(date)"
  case $TARGET in
    r1)  python $D/code/run_demo_alpamayo.py --target r1 --code_root $D/code --pack_dir $D/packs/r1_batch10_full --out_dir $OUT \
           --target_path $ROOT/models/Alpamayo-R1-10B --draft_path $CK --draft_tag $TAG --rope $ROPE --processor_path $PROCESSOR_PATH \
           --scenes c4e45f1a c4fc875e c5237dc0 ${EXTRA:-};;
    r15) python $D/code/run_demo_alpamayo.py --target r15 --code_root $D/code --pack_dir $D/packs/r1_batch10_full --out_dir $OUT \
           --target_path $ROOT/models/Alpamayo-1.5-10B --draft_path $CK --draft_tag $TAG --rope $ROPE --processor_path $PROCESSOR_PATH \
           --vlm_path $ROOT/models/Cosmos-Reason2-8B --scenes c4e45f1a c4fc875e c5237dc0 ${EXTRA:-};;
    autovla) python $D/code/run_demo_autovla.py --code_root $D/code --pack_dir $D/packs/autovla/nuplan_1006_veh52_102 --out_dir $OUT \
           --base_model $ROOT/models/Qwen2.5-VL-3B-Instruct --ckpt $ROOT/models/AutoVLA_PDMS_89.ckpt --draft_path $CK --draft_tag $TAG ${EXTRA:-};;
    orion) python $D/code/run_demo_orion.py --code_root $D/code --pack_dir $D/packs/orion/VanillaNonSignalizedTurnEncounterStopsign_Town12_Route979_Weather9 \
           --out_dir $OUT --lm_path $ROOT/models/orion/orion_lm_llama_fp16 --draft_path $CK --draft_tag $TAG ${EXTRA:-};;
  esac
  echo "VARIANT_EXIT $TARGET $V rc=$? $(date)"
done; done
echo "DEMO_VARIANT_DONE $(date)"
