# Summary of Table 1

Aggregated results of the baseline sweep: 16 baselines and the proposed model, binary and ternary
tasks, 10-fold cross-validation and leave-one-subject-out (LOSO), mean of two seeds (42 and 123).

| File | Content |
|---|---|
| `table1_accuracy.csv` | Accuracy (%) of every method in the four conditions, as in Table 1 of the paper, with the significance of the difference from the proposed model |
| `table1_macro_f1.csv` | Macro-F1 (%) of every method in the four conditions (companion table) |

## Columns

* `params_binary_head`: number of parameters of the two-class model.
* `<task>_<protocol>_acc`, `<task>_<protocol>_macro_f1`: mean over folds and seeds, in percent.
* `<task>_<protocol>_sig`: two-sided paired Wilcoxon signed-rank test of the proposed model
  against the baseline on per-fold accuracy, Holm-Bonferroni corrected over the 16 baselines of
  the condition. `*` p < 0.05, `**` p < 0.01, `***` p < 0.001, `n.s.` not significant.

On the ternary task, the proposed model differs significantly from all 16 baselines under 10-fold
and from 15 of 16 under LOSO.

## Source

The sweep was run on a shared university GPU server with a time-limited allocation (NVIDIA
A100-SXM4-80GB, PyTorch 2.4.1, CUDA 12.1; batch size 128, at most 40 epochs, patience 10). Its
per-fold result files (`bl_<baseline>_seed<seed>_<task>_<protocol>.json`) are no longer available.
The values here are the aggregated output of that sweep as recorded when it finished, on 24 July
2026. They could not be re-checked against the per-fold files.

`run_all_baselines.sh` followed by `aggregate_baselines.py` repeats the sweep and rebuilds these
tables. Results are not bit-identical across GPUs, drivers and library versions.
