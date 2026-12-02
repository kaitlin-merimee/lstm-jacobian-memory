#!/bin/bash
#SBATCH -A <your-account>
#SBATCH -p <your-partition>
#SBATCH -J flowcells
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH --array=0-5
#SBATCH -o logs/flow_cells_%A_%a.out
# Five snow basins: three model versions x two test periods (2009-14, and 1990-99). Cells are always found in Encampment, WY2009-2011. CPU only.
# Submit from the repo root:   mkdir -p logs && sbatch slurm/flow_cells_test.slurm
# When done:   grep -h -E "^ANSWER|^\[find\]" logs/flow_cells_*.out ;  PYTHONPATH=src python src/flow_cells_figures.py
set -eo pipefail
# module load miniconda3   # load your cluster's conda/python module here
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate neuralhydrology
set -u
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 PYTHONPATH=src:${PYTHONPATH:-}
SEEDS=(1 2 3); PERIODS=(recent 1990s)
S=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}; PER=${PERIODS[$((SLURM_ARRAY_TASK_ID / 3))]}
echo "seed $S period $PER"
python src/flow_cells_test.py --seed "$S" --period "$PER"
