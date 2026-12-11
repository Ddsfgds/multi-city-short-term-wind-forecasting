# Multi-City Short-Term Wind Speed Forecasting

Reproducible course project on 1–4 hour wind-speed forecasting for seven KNMI stations. The experiments compare a multidimensional CNN with a 2-D CNN, LSTM, GRU, random forest, XGBoost, and persistence. The chronological test results include 120 trained model runs across five seeds, plus four persistence baselines.

## Download the complete project

- [`dataset.zip`](dataset.zip): the seven original KNMI hourly station ZIPs, aligned observations, and the prepared train/validation/test arrays.
- [`code_results_report.zip`](code_results_report.zip): Python code, tests, configuration, all run-level results, figures, tables, and ICML-style LaTeX report source.
- [`Report.pdf`](Report.pdf): the nine-page report.
- [`metrics_summary.csv`](metrics_summary.csv): compact model comparison table.

Extract **both archives into the same directory** so that `data/`, `models/`, `utils/`, `results/`, and `paper/` sit together. Then follow the full `README.md` inside `code_results_report.zip` for setup and commands. The root-level `run_project.py`, configuration, requirements, and experiment notes are also provided for quick inspection.

## Key result

The multidimensional CNN reached four-hour test MAE **0.902 ± 0.009 m/s** and macro R² **0.766** across five seeds, a **23.7%** MAE reduction from persistence.

## Source and reuse

Meteorological data are from the [Royal Netherlands Meteorological Institute (KNMI)](https://www.knmi.nl/nederland-nu/klimatologie/uurgegevens), which publishes its open data under [CC BY 4.0](https://english.knmidata.nl/open-data). The model implementation adapts the public [multidimensional convolution code](https://github.com/HansBambel/multidim_conv) associated with Trebing and Mehrkanoon (2020); see [`SOURCE_ATTRIBUTION.md`](SOURCE_ATTRIBUTION.md). The original code repository does not state a license, so its reused parts retain their original attribution and should not be assumed to be relicensed here.
