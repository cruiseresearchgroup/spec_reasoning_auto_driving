#!/bin/bash
#SBATCH --account=cruise
#SBATCH --partition=general
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=01:55:00
#SBATCH --output=/path/to/workspace/demo/logs/%x.%j.log
ROOT=/path/to/workspace; D=$ROOT/demo
source $ROOT/miniforge3/etc/profile.d/conda.sh; conda activate $ROOT/envs/alpamayo15
export OPENBLAS_CORETYPE=SkylakeX OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HOME=$ROOT/hf_cache TMPDIR=$ROOT/tmp PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "=== SLURM $(hostname) $(date) job=$SLURM_JOB_ID name=$SLURM_JOB_NAME ==="; nvidia-smi -L
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader | sed 's/^/GPU_AT_START /'
GPUTAG=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/NVIDIA //; s/ /_/g')
[ -f $D/autovla_ref/00a757f8d4e45f8c.pt ] && python $D/code/diag_autovla.py --code_root $D/code --base_model $ROOT/models/Qwen2.5-VL-3B-Instruct \
  --ckpt $ROOT/models/AutoVLA_PDMS_89.ckpt --ref_pt $D/autovla_ref/00a757f8d4e45f8c.pt --pack_dir $D/packs/autovla/nuplan_0628_veh38_384 --k 0 2>&1 | grep -v Warning
for P in $D/packs/autovla/*/; do
  python $D/code/run_demo_autovla.py --code_root $D/code --pack_dir $P --out_dir $D/out/autovla/$GPUTAG \
    --base_model $ROOT/models/Qwen2.5-VL-3B-Instruct --ckpt $ROOT/models/AutoVLA_PDMS_89.ckpt \
    --draft_path $ROOT/release_reproduction/autovla/dflash_L3_b8_flatrope_sft_e8.pt ${EXTRA:-}
done
echo "DEMO_EXIT rc=$? $(date)"
