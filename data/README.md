# Data

This folder is empty on purpose. The CL-Drive dataset is not redistributed here.

1. Obtain CL-Drive from its authors (P. Angkan et al., "Multimodal Brain-Computer Interface for
   In-Vehicle Driver Cognitive Load Measurement: Dataset and Baselines", IEEE Transactions on
   Intelligent Transportation Systems, 2024).
2. Build the arrays:

   ```bash
   python real_data_preprocessing.py --cl_drive_root /path/to/CL-Drive --out_dir data
   ```

   The script expects this layout:

   ```
   CL-Drive/
       EEG/EEG/<participant_id>/eeg_data_level_<1..9>.csv
       ECG/ECG/<participant_id>/ecg_data_level_<1..9>.csv
       Labels/Labels/<participant_id>.csv
   ```

3. Check them:

   ```bash
   python verify_data.py --data_dir data
   ```

Expected result: 3035 windows from 21 participants.

| File | Shape | Type |
|---|---|---|
| `X_eeg.npy` | (3035, 2560, 4) | float32 |
| `X_ecg.npy` | (3035, 5120, 3) | float32 |
| `y_binary.npy` | (3035,) | int64; class counts 1277 and 1758 |
| `y_ternary.npy` | (3035,) | int64; class counts 802, 1587 and 646 |
| `subject_id.npy` | (3035,) | int64 |
