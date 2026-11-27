# CEEMDAN, dimensionality reduction and GRU hybrids for crude oil price forecasting

Code, intermediate decompositions and result tables for the paper

> Does CEEMDAN Help Forecast Crude Oil Prices? A Leakage-Controlled Evaluation of Decomposition, Dimensionality Reduction and GRU Hybrids. *Applied Sciences* (MDPI), under revision.
> Authors: D. Boukredera, S. Ait Kaci Azzou, T. Hanne, A. Achroufene, H. El Bouhissi.

The study compares GRU and LSTM forecasters of WTI spot (SWTI) and futures (FWTI) prices at horizons of 1, 5 and 10 trading days, with and without a rolling (causal) CEEMDAN decomposition and with KPCA or UMAP applied to seven exogenous series. Forecasts are tested against the random walk with the Diebold-Mariano test.

## Data

The exogenous series come from the China Wind Economic Database, a commercial source, and cannot be redistributed here. The data set used in the paper was published by Yan et al. (2021) as supplementary material. `DATA.md` lists the expected columns, the period, the splits and the SHA-256 checksum of the file we used, so that you can check that you are working on the same data. Put the file at `data/data.csv` or set `OIL_DATA`.

## Layout

```
src/
  pipeline.py        data, split, KPCA/UMAP, causal channels, samples, networks, DM test
  decompose.py       rolling CEEMDAN (M = 500), writes the cache
  run_validation.py  validation grid on SWTI (window, delta, 3 seeds)
  selection.py       selection of window and delta on validation
  run_test.py        test forecasts, 9 models x 2 targets x 3 horizons x 3 seeds (+ level versions)
  summarise.py       MAE, relative MAE, DM tests, paired comparisons
  export_forecasts.py  collects all test forecasts in forecasts/forecasts_test.csv
analysis/            supplementary analyses of the appendix (see below)
forecasts/           test-block forecasts of all runs (normalised units)
decompositions/      stored rolling decompositions (if included, see DATA.md)
results/             result tables
```

## Running

```
pip install -r requirements.txt
export OIL_DATA=data/data.csv OIL_CACHE=cache/ceemdan_M500 OIL_OUT=results

python src/decompose.py          # CPU, resumable
python src/run_validation.py     # GPU
python src/selection.py          # prints the selected configurations
python src/run_test.py           # GPU, about 270 runs
python src/summarise.py
```

If you use the stored decompositions, copy them to `$OIL_CACHE` and skip `decompose.py`. The cache holds, for every origin, the last 80 columns of each IMF (the number of IMFs varies between windows; the six fixed channels are built in `to_fixed_channels`).

Splits: training 1997-2011, validation 2012-2014, test 2015 to February 2019. Network weights, early stopping and model selection use training and validation data only. KPCA, UMAP and the normalisation are fitted on the training block. Each model is run with seeds 42, 0 and 123 and the forecast is the mean over seeds.

## Supplementary analyses

The scripts in `analysis/` share the namespace of `src/` (they execute `pipeline.py`, `selection.py` and `run_test.py` first) and write to `$OIL_OUT`. Run them after `run_test.py`.

| script | content |
|---|---|
| `leakage_ladder.py` | steps S0-S3: non-causal versus causal decomposition, test versus validation early stopping (needs the non-causal channels, `OIL_NC`) |
| `ladder_seed_ranges.py` | seed-level ranges for the ladder |
| `channel_grouping.py` | channel comparability and the alternative grouping rule |
| `fixed_origin_decomposition.py` | decomposition from a fixed origin |
| `parameters_and_window.py` | parameter counts; validation sensitivity to the decomposition window |
| `validation_sensitivity.py` | sensitivity of KPCA/UMAP settings on validation |
| `regimes.py`, `rerun_nopc_exog.py`, `nopc_exog_summary.py`, `nopc_exog_update.py`, `robustness_checks.py` | regime split and further robustness checks |

Some comments in these scripts are in French.

## Environment

Python 3.12, TensorFlow 2.19.0, NumPy 2.0.2, pandas 2.3.3, scikit-learn 1.6.1, umap-learn 0.5.11, run on one NVIDIA Tesla T4. Operations are set to be deterministic, but results can still differ slightly on other hardware.

## Citation

Please cite the paper (reference to be completed after publication). Software licence: see `LICENSE`.
