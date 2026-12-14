#!/bin/bash
#SBATCH --account=cruise
#SBATCH --partition=general
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:55:00
#SBATCH --output=/path/to/workspace/demo/logs/%x.%j.log
ROOT=/path/to/workspace
source $ROOT/miniforge3/etc/profile.d/conda.sh
conda activate $ROOT/envs/orion
export HF_HOME=$ROOT/hf_cache TMPDIR=$ROOT/tmp MPLCONFIGDIR=$ROOT/tmp/mplcache XDG_CACHE_HOME=$ROOT/tmp/xdgcache
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OPENBLAS_CORETYPE=SkylakeX
cd $ROOT/code/Orion
echo "=== $(hostname) $(date) job=$SLURM_JOB_ID"; nvidia-smi -L
for F in ${FOLDERS:?}; do
  N=$(basename $F)
  PYTHONPATH=adzoo/orion/..:$PYTHONPATH python $ROOT/demo/code/gen_orion_clip.py \
      adzoo/orion/configs/orion_stage3_cot.py ckpts/Orion.pth --folder $F --out_dir $ROOT/demo/packs/orion/$N ${EXTRA:-}
  echo "CLIP_EXIT $N rc=$?"
done
echo "GEN_ORION_CLIPS_DONE $(date)"
