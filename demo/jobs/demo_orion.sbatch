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
export OPENBLAS_CORETYPE=SkylakeX OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HOME=$ROOT/hf_cache TMPDIR=$ROOT/tmp PYTHONUNBUFFERED=1
echo "=== SLURM $(hostname) $(date) job=$SLURM_JOB_ID name=$SLURM_JOB_NAME ==="; nvidia-smi -L
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader | sed 's/^/GPU_AT_START /'
GPUTAG=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/NVIDIA //; s/ /_/g')
for P in $D/packs/orion/*/; do
  python $D/code/run_demo_orion.py --code_root $D/code --pack_dir $P --out_dir $D/out/orion/$GPUTAG \
    --lm_path $ROOT/models/orion/orion_lm_llama_fp16 --draft_path $ROOT/runs/orion/draft_l4_bs16_mlm/draft_final.pt \
    --draft_tag dflash_L4_b16_flatrope_sft_final ${EXTRA:-}
done
echo "DEMO_EXIT rc=$? $(date)"
