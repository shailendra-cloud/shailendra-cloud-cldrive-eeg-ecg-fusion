# Attention-Based Multimodal EEG-ECG Fusion for Driver Cognitive Load Assessment

Tanisha Bansal, Manasvi Gupta, Manju Khurana and Shailendra Tiwari

Accepted at **CODS 2026**, the ACM India Joint International Conference on Data Science and
Management of Data (13 to 16 December 2026, Gandhinagar, India). This repository holds the code,
the results and the camera-ready version of the paper.

![Overview of the proposed model](docs/fig1_architecture.png)

## Contents

* `clfusion/`: data handling, cross-validation folds, the seven models, training, metrics and
  statistics.
* Top-level scripts: data preparation, experiment runner, cost benchmark, aggregation and
  checks (see [Reproducing the results](#reproducing-the-results)).
* `results/summary/`: aggregated results behind Tables 3 and 4 and Figure 2 of the paper.
* `paper/`: LaTeX source and PDF of the camera-ready version.
* `docs/EXPERIMENTS.md`: the full experiment guide (protocols, inner splits, normalisation,
  training settings, model details).

## Study design

Seven models are trained with one shared pipeline. Only the model constructor changes.

| Model | Parameters (binary) | Description |
|---|---|---|
| Proposed | 2,225,392 | per-modality CBAM residual extractors, self-attention, bidirectional cross-attention, TCN |
| Proposed-S | 120,720 | the same architecture, reduced to the size of GMU |
| GMU | 122,578 | gated multimodal unit over a Conv1D trunk |
| GMU-L | 2,218,274 | GMU enlarged to the size of the proposed model |
| MulT | 428,738 | multimodal transformer for two modalities |
| MulT-L | 2,232,266 | MulT enlarged to the size of the proposed model |
| ECG-only | 1,925,042 | the proposed model without the EEG branch |

Three evaluation protocols are used:

* **Window-level 10-fold (W).** Stratified 10-fold over all 3035 windows, pooled across
  participants. Windows of one drive can fall on both sides of a split.
* **Drive-grouped 10-fold (G).** A drive (one participant at one level) is never split between
  training and test. Participants still appear on both sides.
* **Leave-one-subject-out (L).** One participant is held out per fold (21 folds).

The test fold is never used for model selection. Early stopping, the learning-rate schedule and
the checkpoint are chosen on an inner validation split that mirrors the outer split: random
windows for W, whole drives for G and two whole training participants for L. Each participant is
z-scored with statistics of its inner-training windows only. Two seeds (42 and 123) are run, and
every model sees the same folds, so all comparisons are paired.

The runner also records the held-out accuracy of every epoch. From it, `aggregate.py` reports the
number that the selection rule of the original benchmark would give (best held-out epoch,
`bench_acc`). This measures the size of that selection effect. It is never used as a result.

## Main results

Table 3 of the paper: accuracy / macro-F1 (%), mean of two seeds. LOSO values are averaged over
the 21 participants. Bold: most accurate model per column.

**Binary task**

| Model | W | G | L |
|---|---|---|---|
| Majority class | 57.92 / 36.68 | 57.92 / 36.68 | 58.16 / 34.99 |
| Proposed | 80.10 / 79.46 | **74.91** / 74.06 | 58.70 / 50.11 |
| Proposed-S | 79.92 / 79.33 | 73.38 / 72.44 | **59.16** / 52.57 |
| GMU | 81.85 / 81.33 | 70.76 / 69.65 | 57.40 / 50.05 |
| GMU-L | 82.03 / 81.53 | 69.73 / 68.85 | 59.02 / 51.40 |
| MulT | 81.30 / 80.80 | 71.56 / 70.20 | 50.73 / 43.25 |
| MulT-L | 81.34 / 80.68 | 70.82 / 69.24 | 52.19 / 42.55 |
| ECG-only | **82.11** / 81.46 | 70.60 / 68.68 | 55.70 / 46.63 |

**Ternary task**

| Model | W | G | L |
|---|---|---|---|
| Majority class | 52.29 / 22.89 | 52.29 / 22.89 | 52.68 / 24.64 |
| Proposed | 71.93 / 71.09 | **61.94** / 60.47 | **45.40** / 33.06 |
| Proposed-S | 69.41 / 68.49 | 60.92 / 59.59 | 43.73 / 32.23 |
| GMU | 75.02 / 74.85 | 57.56 / 56.42 | 42.41 / 30.66 |
| GMU-L | **76.39** / 76.01 | 57.22 / 55.61 | 43.80 / 32.98 |
| MulT | 74.53 / 74.03 | 55.95 / 53.41 | 39.72 / 28.10 |
| MulT-L | 72.90 / 72.16 | 54.54 / 53.45 | 42.03 / 27.94 |
| ECG-only | 70.54 / 69.76 | 57.76 / 55.81 | 39.23 / 27.36 |

What the numbers show:

* With window-level folds, the four fusion baselines are ahead of the proposed model on both
  tasks.
* With drive-grouped folds, the proposed model is the most accurate on both tasks. It leads the
  five baselines by 3.35 to 5.19 points on the binary task and by 4.18 to 7.40 points on the
  ternary task. After Holm correction, two of these ten comparisons are significant (Table 4 of
  the paper).
* Every model loses 5 to 19 points of accuracy when windows of one drive can no longer appear on
  both sides of a split.
* Under LOSO, no model is clearly above the majority class, so generalisation to new drivers is
  not shown.

`results/summary/REPORT.md` holds the paired tests, confidence intervals, per-class F1, the
selection-rule comparison and the macro-F1 variants. `results/summary/cost.json` holds the
parameters, GMACs and latency of every model.

## Reproducing the results

The full run takes about a day on one NVIDIA RTX A4000 (16 GB). The reported run used
PyTorch 1.13.1 with CUDA 11.7.

1. Install the dependencies. PyTorch with CUDA is assumed to be installed already.

   ```
   pip install -r requirements.txt
   ```

2. Download CL-Drive from its authors: <https://github.com/Prithila05/CL-Drive>
   (data on Borealis, doi:10.5683/SP3/JJ2YZZ). This repository does not contain the data.

3. Build the window file. The script prints a fingerprint that must match the study:
   3035 windows, binary 1277 / 1758, ternary 802 / 1587 / 646.

   ```
   python prepare_data.py --raw_root /path/to/CL-Drive --out data/cldrive_windows.npz
   ```

   The other input routes (pre-segmented pickles, window arrays) are described in
   `docs/EXPERIMENTS.md`.

4. Run the dress rehearsal (about 1 to 1.5 h). It must end with `PREFLIGHT PASSED`.

   ```
   bash run_all.sh preflight
   ```

5. Run the full sweep, the cost benchmark and the aggregation.

   ```
   bash run_all.sh
   ```

Runs are resumable, and finished folds are skipped. Fold results go to `results/<protocol>/`,
and the summary goes to `results/summary/`. Quick checks: `python selfcheck.py` (CPU, no data)
and `python smoke_test.py --data data/cldrive_windows.npz` (GPU, a few minutes).

## Repository layout

```
clfusion/               package: data, folds, models, train, runner, metrics, stats
prepare_data.py         builds data/cldrive_windows.npz from CL-Drive
run_experiments.py      trains and tests every arm, protocol, task and seed
cost_benchmark.py       parameters, GMACs and latency per 10-s window
aggregate.py            tables, paired tests and REPORT.md
selfcheck.py            CPU self-checks without data
smoke_test.py           short GPU test of every arm
preflight_audit.py      checks of folds, splits and outputs (used by run_all.sh)
inspect_data.py         prints the layout of a CL-Drive folder
speed_probe.py          step time of the proposed model on the local GPU
run_all.sh              the whole sweep, one stage after the other
results/summary/        aggregated results of the final run
paper/                  camera-ready paper (LaTeX source and PDF)
docs/                   experiment guide and README figure
```

## Data

CL-Drive was collected and released by Angkan et al. Please cite their paper when you use the
data: P. Angkan, B. Behinaein, Z. Mahmud, A. Bhatti, D. Rodenburg, P. Hungler and A. Etemad,
"Multimodal Brain-Computer Interface for In-Vehicle Driver Cognitive Load Measurement: Dataset
and Baselines", IEEE Transactions on Intelligent Transportation Systems, 2024,
doi:10.1109/TITS.2023.3345846.

## Citation

If you use this code, please cite the paper:

```bibtex
@inproceedings{bansal2026attention,
  author    = {Bansal, Tanisha and Gupta, Manasvi and Khurana, Manju and Tiwari, Shailendra},
  title     = {Attention-Based Multimodal {EEG-ECG} Fusion for Driver Cognitive Load Assessment},
  booktitle = {ACM India Joint International Conference on Data Science and Management of Data
               (CODS 2026)},
  year      = {2026},
  location  = {Gandhinagar, India},
  publisher = {Association for Computing Machinery}
}
```

The DOI will be added when the proceedings appear.

## Licence

The code is released under the MIT licence (`LICENSE`). The CL-Drive data and the ACM files in
`paper/` (`acmart.cls`, `ACM-Reference-Format.bst`) keep their own licences.

## Contact

Shailendra Tiwari, Department of Computer Science and Engineering, Thapar Institute of
Engineering and Technology, Patiala, India (shailendra@thapar.edu).
