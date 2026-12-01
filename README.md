# Attention-Based Multimodal EEG-ECG Fusion for Driver Cognitive Load Assessment

Tanishq Bansal, Manasvi Gupta, Manju Khurana and Shailendra Tiwari

Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology,
Patiala, India

Code and results for the paper accepted at **CODS 2026**, the ACM India Joint International
Conference on Data Science and Management of Data (13 to 16 December 2026, Gandhinagar, India).

The paper proposes an attention-based network that fuses electroencephalogram (EEG) and
electrocardiogram (ECG) windows to classify a driver's cognitive load on the public CL-Drive
dataset. It compares the network with 16 baselines that are trained through one shared pipeline.

![Architecture of the proposed EEG-ECG fusion network](figures/fig1_architecture.png)

*Figure 1 of the paper. Modality-specific extractors feed attention-based fusion (self-attention
and bidirectional cross-attention), a temporal convolutional network and a classification head.*

## Contents

| Path | Content |
|---|---|
| `model.py`, `train.py` | Proposed model; training and evaluation driver |
| `nets.py`, `model_baselines.py`, `train_baseline.py`, `aggregate_baselines.py`, `run_all_baselines.sh`, `compat.py` | The 16 baselines of Table 1: networks, registry, driver, statistics, sweep runner |
| `model_ablations.py`, `train_ablation.py`, `aggregate_ablations.py`, `run_all_ablations.sh` | The ablation variants of Table 2: networks, driver, statistics, runner |
| `per_class_analysis.py` | Per-class metrics, confusion matrices and per-subject accuracy from saved predictions |
| `real_data_preprocessing.py`, `verify_data.py` | Builds the arrays from CL-Drive; checks their shapes and class counts |
| `baseline_tests.py`, `ablation_tests.py`, `driver_and_aggregator_tests.py`, `per_class_analysis_tests.py`, `killer_tests.py`, `test_model.py` | Unit tests of the models, the drivers and the shared pipeline |
| `run_all.sh`, `check_gpu_util.py`, `probe_env.py` | Runner for the proposed model; GPU log summary; environment report |
| `results/` | Per-fold result files behind Table 2 and Figure 3; summary of Table 1 |
| `figures/` | Figure 1 of the paper: architecture of the proposed model |
| `data/` | Empty. See `data/README.md` |

The Python and shell files are unchanged copies from the project's working folder (version of
23 July 2026). `MANIFEST.sha256` lists their checksums.

## Model

Each modality has its own feature extractor: two parallel 1-D convolutions (kernel sizes 5 and 11
for EEG, 3 and 9 for ECG), followed by residual blocks with CBAM attention (9 for EEG, 8 for ECG)
whose dilation cycles through 1, 2, 4 and 8. The first three blocks use Instance Normalization.
The output is pooled to 128 time steps and projected to 64 dimensions.

A learnable positional encoding is added. Each modality then passes through self-attention, and
two cross-attention blocks let EEG attend to ECG and ECG attend to EEG (4 heads each). The four
sequences are concatenated and fed to a temporal convolutional network (4 blocks, dilations 1, 2,
4 and 8). Its time-averaged output is concatenated with the time-averaged attention features and
goes to a two-layer classifier.

The model has 2,169,712 parameters with a two-class head.

## Data

The experiments use the public CL-Drive dataset (Angkan et al., IEEE Transactions on Intelligent
Transportation Systems, 2024). The dataset is not redistributed here. After obtaining it, build
and check the arrays with:

```bash
python real_data_preprocessing.py --cl_drive_root /path/to/CL-Drive --out_dir data
python verify_data.py --data_dir data
```

EEG (four channels, 256 Hz) and ECG (three leads, 512 Hz) are resampled onto uniform grids and cut
into non-overlapping 10-s windows aligned with the self-reports. Windows with missing samples or
without a self-report are dropped.

| Array | Shape | Content |
|---|---|---|
| `X_eeg.npy` | (3035, 2560, 4) | EEG windows |
| `X_ecg.npy` | (3035, 5120, 3) | ECG windows |
| `y_binary.npy` | (3035,) | 0 = low (score 1 to 4), 1 = high (5 to 9); 1277 and 1758 windows |
| `y_ternary.npy` | (3035,) | 0 = low (1 to 3), 1 = medium (4 to 6), 2 = high (7 to 9); 802, 1587 and 646 windows |
| `subject_id.npy` | (3035,) | Participant of each window; 21 participants, 89 to 162 windows each |

## Evaluation protocol as implemented

All 17 methods and all ablation variants run through the same functions of `train.py`. Only the
model constructor differs. Test T13 of `baseline_tests.py` checks this by function identity.

| Item | Setting |
|---|---|
| Tasks | Binary and ternary cognitive load |
| 10-fold | `StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)` over all windows |
| LOSO | One participant held out per fold (21 folds) |
| Seeds | 42 and 123; the seed of a fold is `seed + fold index` |
| Normalization | Per participant and per channel z-score, without labels. The statistics are computed over all windows of the participant, once, before the folds are formed (`per_subject_normalize`) |
| Loss | Focal loss (gamma 2) with label smoothing 0.1 and per-fold inverse-frequency class weights rescaled to a mean of one |
| Augmentation | Gaussian noise (standard deviation 0.02), temporal warping (up to 10 %) and amplitude scaling (0.9 to 1.1), each applied to a batch with probability 0.5 |
| Mixup | On half of the training batches, lambda drawn from Beta(0.2, 0.2) |
| Optimizer | AdamW, learning rate 1e-3 per 64 samples (2e-3 at batch size 128), weight decay 1e-4 |
| Schedule | Learning rate halved when the monitored loss has not improved for 5 epochs |
| Budget | Batch size 128, at most 40 epochs, early stopping after 10 epochs without improvement |
| Precision | bfloat16 autocast |
| Monitoring and model selection | After every epoch the model is evaluated on the held-out fold. That loss drives the learning-rate schedule, that accuracy drives early stopping, and the reported result of a fold is the one of the epoch with the best held-out accuracy (`train_one_fold`). There is no separate validation split |
| Metrics | Accuracy and macro-F1 per fold, averaged over folds and then over seeds |
| Statistics | Two-sided paired Wilcoxon signed-rank test on per-fold accuracy, Holm-Bonferroni correction within each condition, paired Cohen's d |

## Results

### Table 1: accuracy (%) of the 16 baselines and the proposed model

| Method | Modality | Parameters | Binary 10-fold | Binary LOSO | Ternary 10-fold | Ternary LOSO |
|---|---|---:|---:|---:|---:|---:|
| ShallowConvNet | EEG | 20,722 | 75.17 | 74.71 | 61.68 | 59.13 |
| DeepConvNet | EEG | 276,827 | 57.83 | 67.51 | 47.18 | 49.52 |
| EEGNet | EEG | 3,730 | 72.16 | 69.28 | 50.20 | 45.11 |
| EEGTCNet | EEG | 3,990 | 69.90 | 66.87 | 39.75 | 38.82 |
| ATCNet | EEG | 107,818 | 76.99 | 72.14 | 57.51 | 46.81 |
| EEG Conformer | EEG | 1,825,666 | 70.70 | 70.98 | 56.54 | 50.76 |
| ShallowConvNet | ECG | 32,722 | 59.37 | 70.27 | 46.70 | 54.86 |
| DeepConvNet | ECG | 288,602 | 56.03 | 75.59 | 47.58 | 57.16 |
| EEGNet | ECG | 6,274 | 57.84 | 63.97 | 37.60 | 40.24 |
| EEGTCNet | ECG | 3,974 | 54.46 | 56.22 | 35.29 | 33.57 |
| ATCNet | ECG | 107,786 | 77.51 | 65.77 | 58.45 | 39.30 |
| EEG Conformer | ECG | 3,564,866 | 54.02 | 54.78 | 34.53 | 41.80 |
| Early fusion (concatenation) | Both | 57,634 | 81.05 | 75.28 | 61.85 | 47.07 |
| Late fusion (logit averaging) | Both | 113,700 | 84.35 | 75.85 | 66.36 | 52.61 |
| GMU | Both | 121,698 | 84.78 | 76.87 | 67.63 | 54.52 |
| MulT | Both | 422,178 | 80.61 | 75.09 | 70.43 | 53.43 |
| **Proposed** | Both | 2,169,712 | **85.24** | **77.72** | **77.63** | **64.25** |

Parameter counts are those of the two-class models. The companion macro-F1 table and the
significance of every comparison are in `results/table1_summary/`.

### Table 2: ablation study

`results/ablation_table.txt` holds the table with accuracy, macro-F1, corrected p-values and
effect sizes. It is rebuilt from the per-fold files with:

```bash
python aggregate_ablations.py
```

### Figure 3 and per-class metrics

The per-subject accuracies, the confusion matrices and the per-class precision, recall and F1 are
in `results/per_subject_accuracy.tex`, `results/confusion_matrices.tex` and
`results/per_class_report.txt`. They are rebuilt from the saved predictions with:

```bash
python per_class_analysis.py
```

## Where each result of the paper comes from

| Paper | Files | Run |
|---|---|---|
| Table 1 | `results/table1_summary/` | NVIDIA A100-SXM4-80GB, PyTorch 2.4.1, CUDA 12.1 |
| Table 2 | `results/<variant>_seed<seed>_<task>_<protocol>.json`, `results/ablation_table.txt`, `results/ablation_summary.json` | NVIDIA RTX A4000 (16 GB), PyTorch 2.5.1, CUDA 12.1 |
| Figure 3, per-class metrics | `results/full_seed123_ternary_loso.json`, `results/per_subject_accuracy.tex`, `results/per_class_report.txt`, `results/confusion_matrices.tex` | Same runs as Table 2 |

Notes:

* **Table 1.** The baseline sweep and the matching runs of the proposed model were made on a
  shared university GPU server with a time-limited allocation. The per-fold result files of that
  sweep are no longer available. `results/table1_summary/` holds the aggregated accuracy, macro-F1
  and significance of every method as recorded when the sweep finished.
* **Table 2, full-model row.** It is the mean of two runs: seed 42 from
  `results/<task>_<protocol>.json` (at most 60 epochs, patience 15) and seed 123 from
  `results/full_seed123_<task>_<protocol>.json` (at most 40 epochs, patience 10). All ablation
  variants use 40 epochs and patience 10 for both seeds.
* **Figure 3.** It shows the 21 held-out subjects of the seed-123 run of the full model on the
  ternary task.
* Results are not bit-identical across GPUs, drivers and library versions.

## Reproducing

```bash
pip install -r requirements.txt          # PyTorch with CUDA is assumed to be installed
python test_model.py                     # smoke test

# proposed model, one condition
python train.py --task ternary --protocol loso --batch_size 128 --epochs 40 --patience 10 --seed 42

# ablation study (Table 2), its table and the per-class analysis
BATCH=128 bash run_all.sh                # full model, seed 42 (at most 60 epochs, patience 15)
bash run_all_ablations.sh                # full model, seed 123, and the six variants, both seeds
python aggregate_ablations.py
python per_class_analysis.py

# baseline sweep (Table 1) and its table
bash run_all_baselines.sh
python aggregate_baselines.py --seeds 42 123
```

Each run writes `results/<name>_<task>_<protocol>.json` with the settings and the accuracy and
macro-F1 of every fold. The ablation and baseline drivers also store the true and predicted labels
of every held-out window. Runs are resumable with `--resume`.

## Tests

```bash
python baseline_tests.py
python ablation_tests.py
python driver_and_aggregator_tests.py
python per_class_analysis_tests.py
python killer_tests.py
```

## Citation

```bibtex
@inproceedings{bansal2026attention,
  author    = {Bansal, Tanishq and Gupta, Manasvi and Khurana, Manju and Tiwari, Shailendra},
  title     = {Attention-Based Multimodal {EEG}-{ECG} Fusion for Driver Cognitive Load Assessment},
  booktitle = {ACM India Joint International Conference on Data Science and Management of Data
               (CODS 2026)},
  year      = {2026},
  address   = {Gandhinagar, India},
  publisher = {ACM}
}
```

## License

The code in this repository is released under the MIT License (see `LICENSE`). The CL-Drive
dataset keeps its own license and is not redistributed here.
