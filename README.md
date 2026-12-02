# Jacobian Interpretability of LSTM Memory Timescales

Code and figures for the AGU 2026 talk *Jacobian Interpretability of LSTM Memory Timescales* (Kaitlin Meyer, University of Utah).

Earlier work showed that snowpack can be **read** from the cell states of a streamflow LSTM (Kratzert et al., 2019; Lees et al., 2022). In machine learning, the units that look interpretable are often not the ones a model relies on (Morcos et al., 2018), and patching tests which parts of a model are actually used (Heimersheim & Nanda, 2024). We bring those tests to hydrology: we ask whether what can be read is what the model **uses**, and how long the model holds it. We chain the model's daily Jacobians (partial derivatives of each day's state with respect to the day before) to measure how sensitive flow is to every part of the state, and how long a change in each part lasts.

**Findings** (one LSTM trained on 531 CAMELS basins, three trained versions, water years 2009–2014):

1. **A cell that looks like snow is not used.** Unit 77 tracks snow on the ground (rank correlation 0.96), but changing its stored amount by ±30% on 1 March changes flow by at most 0.004 mm/d.
2. **A few cells hold the snow, and they are found by asking the flow.** Cells are picked once, in one basin (Encampment River, WY2009–2011), from the Jacobian of melt-season flow (SVD of the flow sensitivities), then tested in the other 102 snow basins. The top 20 of these cells carry 83% of the effect of winter snowfall on melt flow. About 20 cells that track snow carry 3%, a linear snow probe 13%, and 20 random cells 1% (medians, 103 basins × 3 model versions).
3. **That store is held until melt.** Nudge it on any day from November to April and the nudge fades in early June, inside the observed centre of melt-season flow (67 basins where at least 30% of precipitation falls on freezing days).
4. **A long memory is not a used memory.** Snow-tracking cells forget in about 10 days and the snow probe holds on for months, but neither changes how much melt water there is.

![Day the store forgets a nudge, against the day of the nudge](figures/nb32_memory_end_date_full_snow30.png)

## Quick start (no data needed)

Every analysis script has a `--toy` mode that runs on a small random LSTM, so you can check the code without the data or trained models:

```bash
conda env create -f environment.yml && conda activate neuralhydrology
PYTHONPATH=src python src/flow_cells_test.py --toy
PYTHONPATH=src python src/memory_per_cell.py --toy --horizon 60 --starts 12-01 03-01
```

## Repository layout

```
configs/        NeuralHydrology configs: the CAMELS benchmark LSTM (3 seeds) and the synthetic-catchment runs
basin_lists/    the 531 CAMELS basins
src/            scripts behind the main talk; each file's header says what it does and how to run it
src/backup/     scripts behind the backup slides
slurm/          batch jobs (account, partition and modules left for you to fill in)
notebooks/      a toy walkthrough of the Jacobian on a tiny LSTM
figures/        the figures used in the talk
```

`src/jtalk_core.py` holds the shared pieces: loading a trained NeuralHydrology model, running 365-day windows, and the forward and backward (chained) Jacobians. The derivatives are analytic (from the LSTM equations, using each day's saved gates and states); a small finite-difference nudge is used only as a check.

## Figures and the scripts that make them

Scripts write their outputs to `analysis/` under short internal names (for example `nb33_talk_recovery_A_allsnow_v2_r20_k20.png`); the figure names below are those files.

| Talk slide | Figure | Script |
|---|---|---|
| Unit 77 looks like snow, but changing it does nothing | `nb31_unit77_06623800_WY2011_2panel.png` | `snow_unit_figure.py --no-hidden --no-sign --no-count-start` |
| The problem: the model and its wiring | `lstm_wiring_real.png` | `lstm_wiring_figure.py --inputs real` |
| The search for snow volume: cells found once, tested in 102 other basins | `nb33_talk_recovery_A_allsnow_v2_r20_k20.png` | `flow_cells_test.py --snow-basins --probe --tag v2` (`slurm/flow_cells_all_snow.slurm`) → `flow_cells_talk_figures.py --all-snow --tag v2 --ks 20 --rand-k 20` |
| Memory of the snow store | `nb32_memory_end_date_full_snow30.png` | `memory_per_cell.py` (`slurm/memory_per_cell.slurm`, `slurm/memory_per_cell_all_snow.slurm`) → `memory_per_cell_check.py` → `memory_per_cell_collect.py` → `memory_per_cell_figures.py --panels 3 --full --min-snow 0.3` |
| Backup: unit 77's hidden state | `nb31_unit77_06623800_WY2011.png` | `snow_unit_figure.py` |
| Backup: where the cells were found vs everywhere else | `nb33_talk_recovery_B_allsnow_v2_r20_k20.png` | `flow_cells_talk_figures.py` (as above) |
| Backup: five basins, including the 1990s | `nb33_talk_recovery_B.png` | `flow_cells_test.py` (`slurm/flow_cells_test.slurm`) → `flow_cells_talk_figures.py` |
| Backup: memory in all 103 snow basins | `nb32_memory_end_date_full.png` | `memory_per_cell_figures.py --panels 3 --full` |
| Backup: first test, directions (PCA, probe, Jacobian directions) | `nb29_recovered.png` | `where_snow_patching.py` → `where_snow_collect.py` → `where_snow_figures.py` |
| Backup: the snow basins | `basins_map_snow.png` | `basins_map.py --snow-basins` |
| Backup: what flow reads from the state | `nb29_store_vs_snow.png` | `where_snow_followup.py` → `where_snow_figures.py` |
| Backup: does the tool recover a planted memory? | `fig_synthetic_two_panel_S2_same_axis.png` | `synthetic_1_generate.py` → `synthetic_2_configs.py` → train (`slurm/train_synthetic.slurm`) → `synthetic_3_recovery.py` → `synthetic_4_figure.py --same-axis` |

## Reproducing the results

You need [NeuralHydrology](https://github.com/neuralhydrology/neuralhydrology), the CAMELS-US data set with Daymet forcing, and, for the snow comparisons, SPIReS snow water equivalent. Point the data paths in `configs/*.yml` (marked `<path-to>`) at your copies, and set `JTALK_ROOT` to the folder that holds `runs/`, `data/` and `analysis/` (default: this repository).

Run from the repository root with `PYTHONPATH=src`, in this order (each slurm file is the batch version of the step):

1. **Train** the benchmark LSTM, three seeds: `slurm/train_camels531*.slurm` (configs in `configs/`; trained on water years 2000–2008, validated on 1980–1989, tested on 1990–1999, analysed on 2009–2014).
2. **Synthetic check**: the synthetic chain in the table above.
3. **Snow reference**: `data_spires_all_basins.py` (`slurm/data_spires_all_basins.slurm`).
4. **Whole-model memory and observed snow lag**: `whole_model_memory.py`, then `whole_model_snow_lag.py`. The first writes the table that defines the snow basins (freezing-day precipitation share above 0.2: 103 basins); the second gives the observed melt timing used in step 8.
5. **Unit 77**: `snow_unit_figure.py`.
6. **First test, directions** (backup): `where_snow_patching.py` (5 basins × 3 seeds) → `where_snow_collect.py` → `where_snow_followup.py` → `where_snow_figures.py`.
7. **Cells flow reads, found once and tested elsewhere**: `flow_cells_test.py`, five basins with the 1990s (`slurm/flow_cells_test.slurm`) and every snow basin with the probe (`slurm/flow_cells_all_snow.slurm`) → `flow_cells_talk_figures.py` (and `flow_cells_figures.py` for diagnostics).
8. **How long it is held**: `memory_per_cell.py` (5 basins × 3 seeds, then every snow basin with `slurm/memory_per_cell_all_snow.slurm`) → `memory_per_cell_check.py` → `memory_per_cell_collect.py` → `memory_per_cell_figures.py`.

Backup-slide analyses are in `src/backup/`; `snow_cells_role.py` needs step 6's outputs.

Trained model weights are not in this repository; they are available on request.

## Scope

One LSTM architecture (256 units, 365-day lookback, NSE loss) trained on 531 CAMELS basins, three random seeds. The cells flow reads are found in one basin and tested in the other 102 snow basins (2009–2014) and, for five basins, in water years 1990–1999. The memory direction is found again in each basin from that basin's own flow sensitivity. Unit numbers are only comparable within one model version. The memory end date matches the typical melt date but does not rank years by melt timing. The linear snow probe here is a ridge regression fitted in each basin. Using these cells to correct the model's snow with observations is a next step: a first blind nudge moves flow in the right direction but by too little outside the basin where the cells were found.

## References

- Heimersheim, S., & Nanda, N. (2024). How to use and interpret activation patching. *arXiv:2404.15255*.
- Kratzert, F., et al. (2019). Towards learning universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets. *Hydrology and Earth System Sciences*.
- Lees, T., et al. (2022). Hydrological concept formation inside long short-term memory (LSTM) networks. *Hydrology and Earth System Sciences*.
- Li, K., Patel, O., Viégas, F., Pfister, H., & Wattenberg, M. (2023). Inference-time intervention: Eliciting truthful answers from a language model. *NeurIPS*.
- Morcos, A. S., Barrett, D. G. T., Rabinowitz, N. C., & Botvinick, M. (2018). On the importance of single directions for generalization. *ICLR*.
- Schut, L., et al. (2025). Bridging the human–AI knowledge gap through concept discovery and transfer in AlphaZero. *PNAS*.
- Tallec, C., & Ollivier, Y. (2018). Can recurrent neural networks warp time? *ICLR*.
- Toms, B. A., Barnes, E. A., & Ebert-Uphoff, I. (2020). Physically interpretable neural networks for the geosciences: Applications to Earth system variability. *JAMES*.

## Acknowledgements

Code development, figure scripting and editing were assisted by Claude (Anthropic), an AI assistant. The study design, analyses, interpretation and conclusions are the author's own.
