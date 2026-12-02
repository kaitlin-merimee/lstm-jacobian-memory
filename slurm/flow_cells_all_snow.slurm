#!/bin/bash
#SBATCH -A <your-account>
#SBATCH -p <your-partition>
#SBATCH -J flowcells_all
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=16G
#SBATCH -t 06:00:00
#SBATCH --array=0-59
#SBATCH -o logs/flow_cells_all_%A_%a.out
# Every snow basin (freezing-day precipitation share above 0.2, from the whole_model_memory table), three model versions, WY2009-2014,
# with the linear snow probe and 5, 10, 15 and 20 flow cells. Cells found once per model version in Encampment WY2009-2011.
# Task t: model version (t % 3) + 1, every 20th basin from basin t // 3. One cached file per basin: resubmitting is safe.
# Submit from the repo root:   mkdir -p logs && sbatch slurm/flow_cells_all_snow.slurm
# Progress:   ls analysis/five_cells/all_snow_cache_v2 | wc -l      (done at 3 x the number of snow basins)
# Figures:    PYTHONPATH=src python src/flow_cells_talk_figures.py --all-snow --tag v2 --ks 20 --rand-k 20
set -eo pipefail
# module load miniconda3   # load your cluster's conda/python module here
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate neuralhydrology
set -u
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTHONPATH=src:${PYTHONPATH:-}
S=$(( SLURM_ARRAY_TASK_ID % 3 + 1 )); T=$(( SLURM_ARRAY_TASK_ID / 3 ))
echo "seed $S slice $T of 20"
python src/flow_cells_test.py --seed "$S" --snow-basins --task "$T" --n-tasks 20 --ks 5 10 15 20 --n-random 3 --probe --tag v2
