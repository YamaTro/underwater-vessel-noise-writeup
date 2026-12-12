# Reproducing the V19 submission

V19 blends 18 ungated LightGBM regressors. The V14 group mean receives 75%
weight and comprises six 520-feature and six 695-feature regressors. The
V16new and V17b group means receive 12.5% each and comprise three 905-feature
regressors each. Each model's prediction is clipped to [0, 1] before averaging.
The V7 classifier fills the diagnostic score column and has zero weight in the
share prediction. The competition ranks only the share by 1 − RMSE. The V19
Public score was **0.78869831** (submission **hT9V3tWn**, 4 December 2026).

## 1. Set up the input files and environment

Unzip this package so that `code_package/` is inside a new reproduction
directory. Run all commands below from the reproduction directory in Bash.
Use Python 3.12.3 and a CPU environment as in the original runs.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r code_package/requirements.txt
mkdir -p data/extracted data/vtuad work
```

The recorded dependency versions are NumPy 2.5.5, pandas 3.1.1, PyArrow 26.0.1,
LightGBM 4.7.0, scikit-learn 1.9.1, and SciPy 1.18.1.

- From the [Zindi Data tab](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge/data),
  obtain `South_African_Real_Acoustics.zip`, `Test.csv` and
  `sample_submission.csv` under the competition data terms. Place them in
  `data/`. The extraction command in step 2 places the station files in
  `data/extracted/acoustics/`.
- From [VTUAD (rebuilt) v1.3.3](https://doi.org/10.5281/zenodo.23773305),
  obtain `vtuad_wav_tanker.zip`, `vtuad_wav_cargo.zip`, and
  `vtuad_wav_passengership.zip` and place them in `data/vtuad/`. Use the
  per-class WAV ZIPs as downloaded. The three archives contain 5, 97, and 71
  clips, respectively, and require roughly 6.7 GB on disk. Hao Yuan, Wenbo Wang,
  Tian Li, Guici Chen, Lingjiang Zeng, and Sixian Liu released this dataset,
  derived from Ocean Networks Canada recordings, under CC BY 4.0. The
  competition declaration is [Zindi discussion 36808](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge/discussions/36808).

The pipeline uses the acoustic measurements and the published VTUAD class
categories. It uses no AIS messages, locations, or traffic features. Test.csv
is read by the submission command for inference only.

## 2. Rebuild the acoustic inputs

```sh
unzip data/South_African_Real_Acoustics.zip -d data/extracted
python code_package/build_windows.py
python code_package/wav_to_tol.py data/vtuad/vtuad_wav_tanker.zip work/vtuad_tanker_tol.npz
python code_package/wav_to_tol.py data/vtuad/vtuad_wav_cargo.zip work/vtuad_cargo_tol.npz
python code_package/wav_to_tol.py data/vtuad/vtuad_wav_passengership.zip work/vtuad_passenger_tol.npz
```

Check for 88,143 South African windows of shape 15 × 25. Before training,
exactly repeated VTUAD band-summary rows are deduplicated within each clip by
`np.unique(axis=0)`, which also sorts the unique rows. The original sampler
uses that ordering. Relative WAV levels are sufficient because the synthesis
scales the external component to the intended share.

## 3. Regenerate the weights

The trained model files are omitted to fit the 10 MB code attachment limit.
The training scripts below regenerate them with fixed seeds. They retain the
training portion of the original experiment scripts through model export.
Run the stages sequentially on a CPU. The shell's `time` command records elapsed time for this reproduction.
If GNU time is available, `/usr/bin/time -v` also reports maximum resident memory.

```sh
for stage in 4 6 7 8 11 12; do
  { time python "code_package/train_v${stage}.py"; } > "work/train_v${stage}.log" 2>&1 || exit 1
done
{ time python code_package/train_v16_v17b.py; } > work/train_v16_v17b.log 2>&1
```

| Stage | Share models | LightGBM seeds | Synthesis seeds |
| --- | --- | --- | --- |
| `train_v4.py` | V3 | 42 | 42 |
| `train_v6.py` | V6 | 43, 44 | 43, 44 |
| `train_v7.py` | V7, plus the separate V7 score classifier | 42 | 42 |
| `train_v8.py` | V8 | 43, 44 | 43, 44 |
| `train_v11.py` | V11 | 51, 52, 53 | 575, 585, 595 |
| `train_v12.py` | V12 | 54, 55, 56 | 605, 615, 625 |
| `train_v16_v17b.py` | V16new | 71, 72, 73 | 775, 785, 795 |
| `train_v16_v17b.py` | V17b | 84, 85, 86 | 905, 915, 925 |

The 695- and 905-feature runs use the synthesis seed `10 × LightGBM seed + 65`.
Each seed trains on 50,000 synthetic examples, with 8,000 examples for early
stopping from the same training-period source pools. Backgrounds come from
the first four per-site time blocks. All mixtures use prior A (50% exact zero,
uniform [0.01, 0.60] for nonzero shares) and a 50:50 split between South African
and VTUAD vessel sources. V3/V6 use tanker and training cargo sources. V7 and
later stages also use training passenger sources. The last 20 cargo and the
last 14 passenger clip names in sorted order are reserved for evaluation.

The V16new models use the full-window generator and add 210 features to the
695-feature set in `featurize3.py`. V17b uses the same features and rebuilds the
hard background band directly from `windows_all.npz`. The nonstationarity score
combines the ranks of negative minute-energy entropy and largest minute-energy
share with weights 0.65 and 0.35. The hard band spans the 80th to below the 98th
percentile within the training pool. V17b draws from this band for 20% of the
zero-share examples and 10% of the positive-share examples, and from the full
training pool for the rest. The combined training script skips existing V16new
and V17b model files so a stopped run can resume.

The original runs used a two-vCPU VM and two LightGBM training threads.
The available historical logs record stages and best iterations. Exact
training wall times, full-test inference runtime, and peak memory were
unavailable in those logs. CPU, compiler, dependency builds, and floating-point
reductions can affect exact bytes even with fixed seeds. Use the original
environment for a byte-level comparison. The V3 training stage also exports a
legacy classifier as part of the original training computation.

See [model_manifest.json](model_manifest.json) for the exact filenames,
feature widths, roles, weights, seeds, file sizes and SHA-256 of the original
exported models. If you already have the matching weights, put them in
`work/` and skip step 3. To regenerate just the submission CSV with those
weights, you can also skip step 2. Holdout generation still requires the
four `.npz` files produced in step 2.

## 4. Generate the submission and evaluate the holdouts

```sh
python code_package/build_holdouts.py
python code_package/make_submission_v19.py evaluate --output work/v19_holdout_scores.json
time python code_package/make_submission_v19.py submit
```

The last command writes `submission_v19.csv`. It expects the original
minute-major column order in `Test.csv`, restores the sample submission's ID
order, and validates the two prediction columns. The expected output is
1,500 rows with mean share 0.1702693563. The SHA-256 of the original submission is
`3417bfa9a90b71e0825bf1a901e7d05e350173b36c700f48f092b6c215f65529`.

The holdout builder uses seed 7 for the sequential SA and cargo low-share
holdouts, seed 11 for the passenger holdout, and a fresh seed 11 for the two
partial-window holdouts. Each contains 2,000 mixtures. For the historical SA
partial holdout, the external vessel pool contains tanker clips and the training
cargo clips. Backgrounds come from the held-out time block. The evaluation
command writes `work/v19_holdout_scores.json` with the following expected scores.

| Holdout | Expected 1 − RMSE |
| --- | --- |
| `sa_lowshare_holdout` | 0.911470 |
| `cargo_lowshare_holdout` | 0.908734 |
| `passenger_lowshare_holdout` | 0.921426 |
| `sa_partial_holdout` | 0.860450 |
| `cargo_partial_holdout` | 0.878179 |

The Public score is a Zindi measurement on undisclosed test labels. The
submission ID above identifies the scored file.
