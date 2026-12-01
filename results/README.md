# Results

## Per-fold result files (Table 2, Figure 3, per-class metrics)

Runs on an NVIDIA RTX A4000 (16 GB) with PyTorch 2.5.1 and CUDA 12.1, 18 to 20 July 2026.

| File | Content |
|---|---|
| `<task>_<protocol>.json` | Full model, seed 42 (`train.py`; batch size 128, at most 60 epochs, patience 15) |
| `full_seed123_<task>_<protocol>.json` | Full model, seed 123 (`train_ablation.py --ablation full`; at most 40 epochs, patience 10) |
| `eeg_only_seed<seed>_<task>_<protocol>.json` | EEG only |
| `ecg_only_seed<seed>_<task>_<protocol>.json` | ECG only |
| `concat_no_attn_seed<seed>_<task>_<protocol>.json` | Concatenation in place of attention fusion |
| `no_cross_attn_seed<seed>_<task>_<protocol>.json` | Self-attention only, no cross-attention |
| `tcn_to_bigru_seed<seed>_<task>_<protocol>.json` | BiGRU in place of the TCN |
| `no_mixup_no_weights_seed<seed>_<task>_<protocol>.json` | No mixup and no class weights |

`<task>` is `binary` or `ternary`, `<protocol>` is `10fold` or `loso`, `<seed>` is 42 or 123. All
ablation variants use batch size 128, at most 40 epochs and patience 10.

Every file stores the settings (`config`), the accuracy and macro-F1 of every fold (`per_fold`) and
their mean and standard deviation. Files written by `train_ablation.py` also store the true and
predicted labels of every held-out window. In LOSO files, `subject` is the held-out participant.

## Aggregated files

| File | Built by | Content |
|---|---|---|
| `ablation_table.txt`, `ablation_table.tex`, `ablation_summary.json` | `aggregate_ablations.py` | Table 2: accuracy and macro-F1 of every variant, change from the full model, Holm-corrected Wilcoxon p-values, Cohen's d |
| `per_class_report.txt`, `per_class_summary.json`, `confusion_matrices.tex` | `per_class_analysis.py` | Confusion matrices and per-class precision, recall and F1 |
| `per_subject_accuracy.tex` | `per_class_analysis.py` | Accuracy of every held-out subject, full model, seed 123 (Figure 3 uses the ternary list) |

## Table 1

See `table1_summary/`.
