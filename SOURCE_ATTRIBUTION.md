# Source attribution and reuse notes

## Data

Raw hourly station archives originate from the Royal Netherlands Meteorological Institute (KNMI). See <https://www.knmi.nl/nederland-nu/klimatologie/uurgegevens> and <https://english.knmidata.nl/open-data>. KNMI states that its open data are licensed under CC BY 4.0; credit KNMI and preserve the license on any redistribution. The processed arrays are derived from these observations using `scripts/prepare_knmi.py`.

## Model implementation

`models/wind_models.py`, `models/layers.py`, `models/attention_augmented_conv.py`, and some legacy data-loading utilities are based on the public companion code by Kevin Trebing and Siamak Mehrkanoon, <https://github.com/HansBambel/multidim_conv>, commit `4c5570819b31e28fedeb78683d6c2a259eaf7dce`. The corresponding paper is Trebing & Mehrkanoon (2020), DOI 10.1109/SSCI47803.2020.9308323. This repository is a course-project adaptation with new preprocessing, baselines, experiments and results. The companion code repository does not show an explicit license; this repository does not grant additional reuse rights for those files.

## Project code

`run_project.py`, `plot_results.py`, `verify_results.py`, `scripts/prepare_knmi.py`, `scripts/run_eda.py`, `models/sequence_models.py`, `utils/project_dataset.py`, and the experiment tables and report were created or adapted for the project workflow. Consult file history and upstream attribution before reuse.
