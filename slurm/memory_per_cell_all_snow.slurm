#!/bin/bash
#SBATCH -A <your-account>
#SBATCH -p <your-partition>
#SBATCH -J cellmem_all
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --mem=24G
#SBATCH -t 08:00:00
#SBATCH --array=0-102
#SBATCH -o logs/memory_all_%A_%a.out
# Memory of the snow store (memory_per_cell) in every snow basin (freezing-day precipitation share above 0.2): one task per basin.
# Start days 1 Oct to 1 May only. Model version 1 by default; for the others:  sbatch --export=ALL,SEEDS="2 3" slurm/memory_per_cell_all_snow.slurm
# Runs already done are skipped. Do not submit a second copy while one is running: two copies of a basin would write the same file.
# Check afterwards:   PYTHONPATH=src python src/memory_per_cell_check.py
# Figures:   python src/memory_per_cell_collect.py ;  python src/memory_per_cell_figures.py --panels 3 --full --min-snow 0.3
set -eo pipefail
# module load miniconda3   # load your cluster's conda/python module here
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate neuralhydrology
set -u
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 PYTHONPATH=src:${PYTHONPATH:-}
B=$(python -c "
import pandas as pd
t = pd.read_csv('analysis/all_basins_memory/nb23_all_basins_memory.csv', dtype={'basin': str}); t['basin'] = t.basin.str.zfill(8)
b = sorted(t.loc[t.cold_precip_share > 0.2, 'basin']); i = $SLURM_ARRAY_TASK_ID
print(b[i] if i < len(b) else '')")
if [ -z "$B" ]; then echo "no basin for task $SLURM_ARRAY_TASK_ID"; exit 0; fi
for S in ${SEEDS:-1}; do
  if [ -f "analysis/cell_memory/nb32_memory_${B}_seed${S}.csv" ]; then echo "basin $B seed $S done already"; continue; fi
  echo "basin $B seed $S"
  python src/memory_per_cell.py --basin "$B" --seed "$S" --starts 10-01 11-01 12-01 01-01 02-01 03-01 04-01 05-01
done
