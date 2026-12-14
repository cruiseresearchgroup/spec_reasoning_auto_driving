#!/bin/bash
#SBATCH --account=cruise
#SBATCH --partition=general
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=01:55:00
#SBATCH --output=/path/to/workspace/demo/logs/%x.%j.log
ROOT=/path/to/workspace
D=$ROOT/demo
source $ROOT/miniforge3/etc/profile.d/conda.sh
conda activate $ROOT/envs/alpamayo15
export OPENBLAS_CORETYPE=SkylakeX OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME=$ROOT/hf_cache TMPDIR=$ROOT/tmp PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PROCESSOR_PATH=$ROOT/models/Qwen3-VL-2B-Instruct
export VLM_PATH=${VLM_PATH:-Qwen/Qwen3-VL-8B-Instruct}
TARGET=${TARGET:-r1}
echo "=== SLURM $(hostname) $(date) job=$SLURM_JOB_ID name=$SLURM_JOB_NAME TARGET=$TARGET ==="
nvidia-smi -L
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader | sed 's/^/GPU_AT_START /'
case $TARGET in
  r1)  TP=$ROOT/models/Alpamayo-R1-10B
       DP=$ROOT/release_reproduction/alpamayo_r1/dflash_L4_b16_flatrope_sft_final.pt
       TAG=dflash_L4_b16_flatrope_sft_final; VP="";;
  r15) TP=$ROOT/models/Alpamayo-1.5-10B
       DP=$ROOT/runs/alpamayo15/r15_dflash_L4_b16_1d_ep30_v3excl/draft_epoch_8.pt
       TAG=dflash_L4_b16_flatrope_sft_e8; VP="--vlm_path $ROOT/models/Cosmos-Reason2-8B";;
esac
GPUTAG=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/NVIDIA //; s/ /_/g')
python $D/code/run_demo_alpamayo.py --target $TARGET --code_root $D/code \
  --pack_dir $D/packs/r1_batch10_full --out_dir $D/out/$TARGET/$GPUTAG \
  --target_path $TP --draft_path $DP --draft_tag $TAG --processor_path $PROCESSOR_PATH $VP ${EXTRA:-}
echo "DEMO_EXIT rc=$? $(date)"
