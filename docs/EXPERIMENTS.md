# Experiment guide

This guide describes how the experiments of the camera-ready version are run: the two plans, the protocols, the
inner validation splits, the normalisation, the training settings and the model details. The code
in this repository is the exact version that produced `results/summary/` (run of 8 November 2026).

| Plan | Question | Arms | Protocols |
|---|---|---|---|
| `capacity` | Do the gains of the proposed model come from its size? | proposed (2.2 M), proposed_s (0.12 M), GMU (0.12 M), GMU-L (2.2 M), MulT (0.43 M), MulT-L (2.2 M) | 10-fold, LOSO |
| `grouped` | How much does window-level 10-fold overstate accuracy through adjacent windows of the same drive? | same six arms | drive-grouped 10-fold |

`--plan all` runs both (2 tasks x 2 seeds; 984 fold trainings for the six arms, 164 per arm).
The ECG-only arm (`--arms ecg_only`) adds another 164. Everything is self-contained: the package
reads CL-Drive, builds the windows, trains, tests, runs the statistics, and writes LaTeX-ready rows.

All arms share one training pipeline; only the model constructor changes. All numbers in the
result tables come from this package, so the tables are internally consistent.

---------------------------------------------------------------------------

## 0. Requirements

Python 3.9+, PyTorch >= 2.1 with CUDA, plus

```
pip install -r requirements.txt
```

(numpy, scipy, scikit-learn >= 1.1, pandas; openpyxl only if your label files are .xlsx).
An existing environment with torch already works; only the small packages are needed.

**PyTorch < 2.0 (e.g. 1.13.1):** bfloat16 convolutions run on cuDNN only when the environment
variable `TORCH_CUDNN_V8_API_ENABLED=1` is set; otherwise PyTorch falls back to a per-sample
implementation that made the proposed model about 20x slower on an RTX A4000 (7.6 s instead of
0.39 s per training step). All scripts set the variable themselves; `speed_probe.py` measures
the step time of the proposed model on your GPU.

## 1. Build the window file (once)

Pick the route that matches what you have on disk.

**Raw CL-Drive download** (folders `EEG/`, `ECG/`, `Labels/`, one sub-folder per participant):

```
python prepare_data.py --raw_root /path/to/CL-Drive --out data/cldrive_windows.npz
```

**Pre-segmented pickles** (lists of dicts with `eeg_segment` / `ecg_segment` DataFrames,
`label`, `participant`, `level`, `start_time`):

```
python prepare_data.py --pickles segments_eeg.pkl segments_ecg.pkl --out data/cldrive_windows.npz
```

**Your own window arrays** in an .npz (raw 1-9 scores are needed, not only the binary/ternary labels):

```
python prepare_data.py --npz_in my.npz --keys eeg=X_eeg ecg=X_ecg score=score subject=subject level=level --out data/cldrive_windows.npz
```

**Folder of window arrays as used for the paper** (`X_eeg.npy`, `X_ecg.npy`, `subject_id.npy`,
`y_binary.npy`, `y_ternary.npy`; [N, T, C] or [N, C, T]):

```
python prepare_data.py --npy_dir /path/to/CL_Drive_Enhanced/data --out data/cldrive_windows.npz
```

These arrays have no 1-9 scores and no level ids. A representative score that reproduces both
label sets exactly is stored instead (only the labels are used). The drive groups of the grouped
protocol are reconstructed from the stored order (participant by participant, levels 1-9, 18
windows each): if the signals are continuous across window boundaries, a group is a run of
continuous windows, accepted only after the known drive boundaries of the participants with
complete sessions (162 windows) are separated perfectly from all other window pairs; otherwise
18 consecutive windows form a group (`--groups auto|continuity|block18`, default `auto`). The
choice and its diagnostics are printed and saved in `data/prepare_report.json`.

### Checking the data

The script prints a fingerprint. It should say **MATCHES THE PAPER**:
3035 windows; binary 1277 / 1758; ternary 802 / 1587 / 646.
If it does not, do not start the sweep: run

```
python inspect_data.py --root /path/to/CL-Drive
```

and look at `inspect_report.txt` and `data/prepare_report.json`.

## 2. Quick checks (optional but recommended)

CPU only, no data, one to two minutes:

```
python selfcheck.py
```

GPU smoke test, 2-5 minutes: measures memory and speed of every arm, runs every arm for
2 epochs on one fold of every protocol, tests the aggregation, and prints a time
estimate for the full sweep on your GPU:

```
python smoke_test.py --data data/cldrive_windows.npz
```

## 3. Run the experiments

Everything below in one go, one stage after the other. First the dress rehearsal (about
1-1.5 h): self-checks, real-data checks of folds, inner splits, normalisation and checkpoint
restoring, then every stage with 1 epoch per fold into `results_preflight/`, then an audit of
every fold file and of all outputs. It ends with `PREFLIGHT PASSED` or `PREFLIGHT FAILED`:

```
nohup bash run_all.sh preflight > preflight.log 2>&1 &
```

Then the full sweep (about a day on an RTX A4000; it refuses to start without a passed preflight,
`bash run_all.sh force` skips that check):

```
nohup bash run_all.sh > run_all.log 2>&1 &
```

Or stage by stage. The runs are resumable: every fold writes `results/<protocol>/<task>/<arm>/seed<s>/foldNN.json`,
and finished folds are skipped when a command is started again.

Light arms (0.1-0.4 M parameters), three processes sharing the GPU:

```
python run_experiments.py --data data/cldrive_windows.npz --plan all --arms proposed_s gmu mult --workers 3
```

Capacity-matched baselines (2.2 M parameters):

```
python run_experiments.py --data data/cldrive_windows.npz --plan all --arms gmu_l mult_l --workers 2
```

Proposed model (2.2 M parameters, the heaviest arm), one process:

```
python run_experiments.py --data data/cldrive_windows.npz --plan all --arms proposed
```

The ECG-only variant (about a third of the time of `proposed`), which compares fusion with
ECG alone at matched settings:

```
python run_experiments.py --data data/cldrive_windows.npz --plan all --arms ecg_only
```

For a long run, start it with `nohup ... > run_proposed.log 2>&1 &`.
If the GPU runs out of memory, the runner automatically retries the fold with gradient
accumulation (the effective batch stays 128), so no manual change is needed.
Two machines (e.g. A4000 and DGX) can share the work: run different `--arms` on each and
copy both `results/` trees into one folder before step 5 (file names never collide).

`--dry_run` lists what is still pending. `--seeds`, `--tasks`, `--protocols` restrict a run.
A finished fold is only skipped if it was produced with the same data file and training settings;
otherwise it is recomputed. The runner refuses to start if the data fingerprint does not match the
paper (override with `--force`), and `--synthetic` test runs write to `results_synthetic/`.

## 4. Inference cost

```
python cost_benchmark.py --out results/summary
```

Parameters, GMACs per 10-s window, and GPU/CPU latency per window.

## 5. Aggregate

```
python aggregate.py --results results
```

## 6. Outputs

The files that summarise a run:

* `results/summary/` (REPORT.md, CSV files, `*_rows.tex`, `cost.json`,
  `per_subject_ternary_loso.csv`, `confusion_ternary_loso.json`)
* `results/dataset_fingerprint.json` and `data/prepare_report.json`
* the `results/manifest_*.json` files (GPU, versions, parameter counts)

The fold JSONs (`results/<protocol>/...`) hold the per-fold details.

---------------------------------------------------------------------------

## Protocol details

* **10-fold (`kfold`)**: `StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)` over
  all 3035 windows pooled across participants (record-wise, as in the original benchmark and prior CL-Drive work).
* **LOSO (`loso`)**: one participant held out per fold (21 folds).
* **Drive-grouped 10-fold (`gkfold`)**: stratified group 10-fold with group = participant x level,
  i.e. one continuous 3-min drive. A drive never contributes windows to both training and test, so
  adjacent, auto-correlated windows cannot leak; participants still appear on both sides
  (within-subject). The groups are shuffled with the seed and `StratifiedGroupKFold(shuffle=False)`
  is applied, because `shuffle=True` is not correctly stratified in scikit-learn <= 1.7; this gives
  the same folds on every scikit-learn version (so two machines produce paired folds).
* **Inner validation split** (early stopping, LR-on-plateau, checkpoint selection): about 10% of the
  outer training part, and it mirrors the outer split: random windows, stratified (`kfold`); whole
  drive groups (`gkfold`); two whole training participants (`loso`, stratified group split), so that
  model selection sees the same kind of generalisation as the test. The test fold is never used for
  training decisions or model selection. (The original benchmark code, behind Tables 1 and 2 of the manuscript, used the held-out fold
  itself as its validation set and reported the held-out accuracy of its best epoch. To show the size of that
  effect, the held-out accuracy of every epoch is recorded here as well, and `aggregate.py` reports
  the benchmark-rule number, `bench_acc`, next to the main result in `summary_bench_rule.csv`.)
* **Normalisation**: per-channel z-score of every participant with that participant's own
  statistics, never using labels. A participant with training windows (every participant in the
  10-fold protocols, the 20 training participants in LOSO) gets the statistics of its inner
  training windows only, so its test windows never contribute. The held-out LOSO participant gets
  the statistics of its own windows (unsupervised per-driver calibration), as in the original runs
  of Table 1, which z-scored every participant over all of its windows before splitting.
* **Seeds**: 42 and 123 (two seeds); per-fold seed = seed + fold index.
  The same folds are used for every arm, so arm comparisons are paired.
* **Training** (identical for all arms; settings of the benchmark code, confirmed from the saved
  configs of the ablation batch): focal loss (gamma 2, label smoothing 0.1) with per-fold
  inverse-frequency class weights rescaled to average 1; Gaussian-noise and amplitude-scaling
  augmentation; mixup on 50% of batches (Beta(0.2, 0.2)); AdamW with base lr 1e-3 per 64 samples
  scaled linearly with the batch size (2e-3 at batch 128), weight decay 1e-4, no gradient clipping;
  LR halved on validation-loss plateau (patience 5); at most 40 epochs, early stopping patience 10 on
  validation accuracy (strict improvement), best checkpoint restored; bf16 autocast.
* **Metrics**: accuracy and macro-F1 averaged over folds (LOSO: over the 21 participants), then over
  seeds, as in Table 1. Pooled metrics and an all-classes macro-F1 variant are reported as well.
* **Statistics**: paired two-sided Wilcoxon signed-rank tests (units: folds for 10-fold,
  participants for LOSO; seed-averaged), Holm-Bonferroni within each task x protocol family,
  paired Cohen's d, and 95% bootstrap CIs of the mean paired difference.

## Model details

| Arm | Params (binary) | Description |
|---|---|---|
| `proposed` | 2,225,392 | re-implementation of Section 3 (2,169,712 in the original code) |
| `proposed_s` | 120,720 | same architecture, widths reduced (extractor 16 channels, d = 14, 2 heads, TCN width 56, FC 48) to GMU's size |
| `gmu` | 122,578 | GMU over a shared strided Conv1D trunk (3 layers, 64 channels per modality) |
| `gmu_l` | 2,218,274 | same, trunk 256 channels, GMU/classifier width 560 |
| `mult` | 428,738 | MulT for two modalities: trunk 64 channels, d = 64, 2 cross-modal + 1 self-attention layer per direction |
| `mult_l` | 2,232,266 | same, trunk 152 channels, d = 128, 8 heads, 3 cross-modal + 1 self layers |
| `ecg_only` | 1,925,042 | the proposed model without the EEG branch |

Choices that the original paper did not state and that are fixed here: SiLU between the two dilated
convolutions of a residual block; dilation cycle (1, 2, 4, 8, 16) repeated; CBAM reduction 16
(4 for `proposed_s`); dropout 0.1 in attention and TCN, 0.3 before the classifier; causal TCN.
The ablation arms of Table 2 (`eeg_only`, `ecg_only`, `concat`, `selfattn`, `bigru`) are also
implemented and can be run with `--arms`, but they are not part of the two plans.
