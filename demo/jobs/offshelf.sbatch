#!/bin/bash
#SBATCH --account=cruise
#SBATCH --partition=general
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=01:55:00
#SBATCH --output=/path/to/workspace/demo/logs/%x.%j.log
ROOT=/path/to/workspace; D=$ROOT/demo; C=$D/code; R=$D/results_offshelf; mkdir -p $R
source $ROOT/miniforge3/etc/profile.d/conda.sh; conda activate $ROOT/envs/alpamayo15
export OPENBLAS_CORETYPE=SkylakeX OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME=$ROOT/hf_cache TMPDIR=$ROOT/tmp PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PROCESSOR_PATH=$ROOT/models/Qwen3-VL-2B-Instruct VLM_PATH=${VLM_PATH:-Qwen/Qwen3-VL-8B-Instruct}
TARGETS=${TARGETS:-${TARGET:?}}; VARIANTS=${VARIANTS:-"flat 3d aarl"}
echo "=== SLURM $(hostname) $(date) job=$SLURM_JOB_ID name=$SLURM_JOB_NAME TARGETS=$TARGETS VARIANTS=$VARIANTS ==="; nvidia-smi -L
GPUTAG=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/NVIDIA //; s/ /_/g')
for TARGET in $TARGETS; do for V in $VARIANTS; do
  source $D/variant_map_alpha.sh $TARGET $V || continue
  J=$R/${TARGET}_${V}_${GPUTAG}.json; L=$R/${TARGET}_${V}_${GPUTAG}.log
  echo "=== OFFSHELF $TARGET $V $(date) ck=$CK gpu=$GPUTAG" | tee -a $L
  case $TARGET in
    r1)  X=""; [ "$ROPE" = 3d ] && X="--use_mrope3d_draft"
         PYTHONPATH=$C/alpamayo_r1_src:$C/dflash_src python $C/offshelf/eval_offshelf_r1.py --target_path $ROOT/models/Alpamayo-R1-10B \
           --draft_path $CK --clips_dir $ROOT/data/alpamayo_clips_offshelf --uuids_file $ROOT/data/alpamayo_clips_offshelf/test_offshelf_uuids.json \
           --offset 0 --num_clips 1000 --num_draft_layers 4 --block_size 16 --num_target_features 5 $X --output_json $J ${EXTRA:-} 2>&1 | tee -a $L;;
    r15) PYTHONPATH=$C/alpamayo15_src:$C/alpamayo_r1_src:$C/dflash_src python $C/offshelf/eval_offshelf_r15.py --target_path $ROOT/models/Alpamayo-1.5-10B \
           --clips_dir $ROOT/data/target_coc_outputs_alpamayo15_offshelf --num_clips 1000 --offset 0 --max_new_tokens 64 --num_target_features 5 \
           --draft $TAG:$CK:4:16:$ROPE --output_json $J ${EXTRA:-} 2>&1 | tee -a $L;;
    autovla) python $C/offshelf/eval_offshelf_autovla.py --code_root $C --base_model $ROOT/models/Qwen2.5-VL-3B-Instruct --ckpt $ROOT/models/AutoVLA_PDMS_89.ckpt \
           --draft_path $CK --draft_tag $TAG --data_dir $ROOT/data/autovla_target_outputs_nuplan_test --out_json $J ${EXTRA:-} 2>&1 | tee -a $L;;
    orion) PYTHONPATH=$C/orion_src python $C/offshelf/eval_offshelf_orion.py --orion_llm $ROOT/models/orion/orion_lm_llama_fp16 --data_dir $ROOT/data/orion_splits/test_off \
           --draft_ckpt $CK --num_draft_layers 4 --block_size 16 --num_clips 300 --skip_first 0 --rounds all ${EXTRA:-} 2>&1 | tee -a $L;;
  esac
  echo "OFFSHELF_EXIT $TARGET $V rc=${PIPESTATUS[0]} $(date)" | tee -a $L
done; done
echo "OFFSHELF_JOB_DONE $(date)"
