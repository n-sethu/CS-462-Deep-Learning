#!/bin/bash
#SBATCH --job-name=member-swap
#SBATCH --partition=unlimited
#SBATCH --array=1-10%2
#SBATCH --mem=4G
#SBATCH --time=00:25:00
#SBATCH --output=results/member_swap/slurm-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
/common/system/venv/python312/bin/python -B -u -m src.member_swap --ensemble "$SLURM_ARRAY_TASK_ID"
