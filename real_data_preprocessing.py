"""
Real CL-Drive preprocessing, written against the actual verified file structure:

    CL-Drive/
        EEG/EEG/<participant_id>/eeg_data_level_<1..9>.csv
                                  eeg_baseline_level_<1..9>.csv   (unused)
        ECG/ECG/<participant_id>/ecg_data_level_<1..9>.csv
                                  ecg_baseline_level_<1..9>.csv   (unused)
        Labels/Labels/<participant_id>.csv

Verified column formats (from screenshots of real files):
    EEG csv columns : Timestamp, TP9, AF7, AF8, TP10               (256 Hz nominal)
    ECG csv columns : Timestamp, ECG LL-RA, ECG LL-RA, ECG LA-RA,
                       ECG LA-RA, ECG Vx-RL, ECG Vx-RL, CAL
                       -> pairs are (raw_adc, calibrated_mV); we use the
                          calibrated (2nd) column of each pair.
                       -> ECG rows alternate: roughly every other row is
                          blank for a given channel pair (dual-board logging
                          artifact), so we drop NaN rows per-channel then
                          resample onto a uniform time grid.
    Labels xlsx     : columns = time, lvl_1 ... lvl_9
                       time = 10, 20, ..., 180 (seconds, elapsed within level)
                       lvl_N = self-reported Likert score (1-9) at that time,
                       covering the preceding 10-second window.

This script builds the final .npy arrays used by train.py.
"""

import os
import glob
import numpy as np
import pandas as pd
from scipy import signal as scipy_signal

EEG_SR = 256
ECG_SR = 512
WINDOW_SEC = 10
EEG_WIN_LEN = EEG_SR * WINDOW_SEC   # 2560
ECG_WIN_LEN = ECG_SR * WINDOW_SEC   # 5120
N_LEVELS = 9
N_WINDOWS_PER_LEVEL = 18  # 180s / 10s

EEG_CHANNEL_ORDER = ["AF7", "AF8", "TP9", "TP10"]   # fixed output order


def find_participant_ids(cl_drive_root):
    labels_dir = os.path.join(cl_drive_root, "Labels", "Labels")
    files = glob.glob(os.path.join(labels_dir, "*.csv"))
    pids = sorted(int(os.path.splitext(os.path.basename(f))[0]) for f in files)
    return pids


def load_labels(cl_drive_root, participant_id):
    path = os.path.join(cl_drive_root, "Labels", "Labels", f"{participant_id}.csv")
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    assert "time" in df.columns, f"Unexpected label columns: {df.columns.tolist()}"
    return df  # columns: time, lvl_1 ... lvl_9


def load_eeg_level(cl_drive_root, participant_id, level):
    path = os.path.join(cl_drive_root, "EEG", "EEG", str(participant_id),
                         f"eeg_data_level_{level}.csv")
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    t = df["Timestamp"].to_numpy(dtype=np.float64)
    t = t - t[0]  # make relative to start of this level's recording
    sig = df[EEG_CHANNEL_ORDER].to_numpy(dtype=np.float32)
    return t, sig  # t: [T], sig: [T, 4]


def load_ecg_level(cl_drive_root, participant_id, level):
    path = os.path.join(cl_drive_root, "ECG", "ECG", str(participant_id),
                         f"ecg_data_level_{level}.csv")
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    t_raw = df.iloc[:, 0].to_numpy(dtype=np.float64)
    t_raw = t_raw - t_raw[0]

    # Columns 1,3,5 = raw ADC; columns 2,4,6 = calibrated values (see docstring).
    # Use .iloc by position since header names repeat (LL-RA appears twice etc).
    cal_cols = [2, 4, 6]  # 0-indexed positions of calibrated columns
    channels = []
    for col_idx in cal_cols:
        vals = df.iloc[:, col_idx].to_numpy(dtype=np.float64)
        mask = ~np.isnan(vals)
        t_ch = t_raw[mask]
        v_ch = vals[mask]
        if len(t_ch) < 10:
            # channel is empty or near-empty (sensor dropout for this level) -
            # not enough real samples to build a usable window from
            raise ValueError(f"ECG channel at column {col_idx} has only "
                              f"{len(t_ch)} valid samples - likely dropout")
        # resample this channel onto a uniform 512 Hz grid over the session span
        duration = t_ch[-1] - t_ch[0]
        n_samples = int(duration * ECG_SR)
        t_uniform = np.linspace(t_ch[0], t_ch[-1], n_samples)
        v_uniform = np.interp(t_uniform, t_ch, v_ch)
        channels.append(v_uniform)

    min_len = min(len(c) for c in channels)
    channels = [c[:min_len] for c in channels]
    sig = np.stack(channels, axis=1).astype(np.float32)  # [T, 3]
    t_common = np.linspace(0, min_len / ECG_SR, min_len)
    return t_common, sig


def resample_to_rate(t, sig, target_sr):
    """Resample an unevenly-sampled (t, sig) series onto a uniform target_sr grid."""
    duration = t[-1] - t[0]
    n_samples = int(duration * target_sr)
    t_uniform = np.linspace(t[0], t[-1], n_samples)
    out = np.stack([
        np.interp(t_uniform, t, sig[:, c]) for c in range(sig.shape[1])
    ], axis=1)
    return out.astype(np.float32)


def likert_to_binary(score):
    return 0 if score <= 4 else 1


def likert_to_ternary(score):
    if score <= 3:
        return 0
    elif score <= 6:
        return 1
    else:
        return 2


def build_dataset(cl_drive_root, out_dir="data"):
    os.makedirs(out_dir, exist_ok=True)
    participant_ids = find_participant_ids(cl_drive_root)
    print(f"Found {len(participant_ids)} participants: {participant_ids}")

    X_eeg, X_ecg = [], []
    y_bin, y_tern, subj_ids = [], [], []
    n_skipped = 0

    for pid in participant_ids:
        labels_df = load_labels(cl_drive_root, pid)

        for level in range(1, N_LEVELS + 1):
            lvl_col = f"lvl_{level}"
            if lvl_col not in labels_df.columns:
                continue

            try:
                t_eeg, eeg_sig = load_eeg_level(cl_drive_root, pid, level)
                eeg_uniform = resample_to_rate(t_eeg, eeg_sig, EEG_SR)

                t_ecg, ecg_sig = load_ecg_level(cl_drive_root, pid, level)
                ecg_uniform = resample_to_rate(t_ecg, ecg_sig, ECG_SR)
            except FileNotFoundError:
                print(f"  [skip] participant {pid} level {level}: file not found")
                continue
            except (ValueError, IndexError) as e:
                print(f"  [skip] participant {pid} level {level}: {e}")
                continue

            for w in range(N_WINDOWS_PER_LEVEL):
                eeg_start, eeg_end = w * EEG_WIN_LEN, (w + 1) * EEG_WIN_LEN
                ecg_start, ecg_end = w * ECG_WIN_LEN, (w + 1) * ECG_WIN_LEN

                if eeg_end > len(eeg_uniform) or ecg_end > len(ecg_uniform):
                    n_skipped += 1
                    continue  # not enough samples for a full 10s window

                eeg_win = eeg_uniform[eeg_start:eeg_end]
                ecg_win = ecg_uniform[ecg_start:ecg_end]

                if np.isnan(eeg_win).any() or np.isnan(ecg_win).any():
                    n_skipped += 1
                    continue

                label_row = labels_df.iloc[w]  # row w corresponds to time=(w+1)*10
                score = label_row[lvl_col]
                if pd.isna(score):
                    n_skipped += 1
                    continue

                X_eeg.append(eeg_win)
                X_ecg.append(ecg_win)
                y_bin.append(likert_to_binary(int(score)))
                y_tern.append(likert_to_ternary(int(score)))
                subj_ids.append(pid)

        print(f"  participant {pid}: total samples so far = {len(X_eeg)}")

    X_eeg = np.array(X_eeg, dtype=np.float32)
    X_ecg = np.array(X_ecg, dtype=np.float32)
    y_bin = np.array(y_bin, dtype=np.int64)
    y_tern = np.array(y_tern, dtype=np.int64)
    subj_ids = np.array(subj_ids, dtype=np.int64)

    np.save(os.path.join(out_dir, "X_eeg.npy"), X_eeg)
    np.save(os.path.join(out_dir, "X_ecg.npy"), X_ecg)
    np.save(os.path.join(out_dir, "y_binary.npy"), y_bin)
    np.save(os.path.join(out_dir, "y_ternary.npy"), y_tern)
    np.save(os.path.join(out_dir, "subject_id.npy"), subj_ids)

    print(f"\nDone. {len(X_eeg)} samples saved to {out_dir}/ ({n_skipped} windows skipped).")
    print("Binary label distribution:", np.bincount(y_bin))
    print("Ternary label distribution:", np.bincount(y_tern))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cl_drive_root", required=True,
                         help=r'e.g. C:\Users\Hp\Downloads\CL-Drive')
    parser.add_argument("--out_dir", default="data")
    args = parser.parse_args()
    build_dataset(args.cl_drive_root, args.out_dir)
