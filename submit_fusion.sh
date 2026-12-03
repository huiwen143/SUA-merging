#!/bin/bash
#SBATCH --job-name=super_fusion
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail

# Submit from the repository root; all paths must be shared by the nodes.
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
PYTHON=${PYTHON:-python}
CONFIG=${1:-config.json}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

srun --nodes=1 --ntasks=1 --cpus-per-task=1 --cpu-bind=cores \
  "$PYTHON" -m super_fusion --config "$CONFIG" prepare

srun --kill-on-bad-exit=1 --nodes=4 --ntasks=4 --ntasks-per-node=1 \
  --cpus-per-task=12 --cpu-bind=cores \
  "$PYTHON" -m super_fusion --config "$CONFIG" compute

srun --kill-on-bad-exit=1 --nodes=4 --ntasks=40 --ntasks-per-node=10 \
  --cpus-per-task=1 --cpu-bind=cores \
  "$PYTHON" -m super_fusion --config "$CONFIG" merge

srun --kill-on-bad-exit=1 --nodes=4 --ntasks=40 --ntasks-per-node=10 \
  --cpus-per-task=1 --cpu-bind=cores \
  "$PYTHON" -m super_fusion --config "$CONFIG" validate
