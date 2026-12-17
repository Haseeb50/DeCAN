import glob
import math
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from decan.data.datasets import CLASS_NAMES

WESAD_SUBJECTS = [subject for subject in range(2, 18) if subject != 12]
WESAD_FS = 32
WESAD_LABEL_FS = 700
WESAD_CHEST_SIGNALS = ["ECG", "EMG", "EDA", "Temp", "Resp", "ACC"]
WESAD_WRIST_RATES = {"BVP": 64, "EDA": 4, "TEMP": 4, "ACC": 32}

PAMAP2_SUBJECTS = list(range(101, 109))
PAMAP2_ACTIVITIES = [1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24]
PAMAP2_BLOCKS = {"hand": 4, "chest": 21, "ankle": 38}
PAMAP2_OFFSETS = [2, 3, 4, 8, 9, 10, 11, 12, 13]


def _letters(text):
    return re.sub(r"[^a-z]", "", text.lower())


def _constant_runs(values):
    changes = np.flatnonzero(np.diff(values)) + 1
    return zip(np.r_[0, changes], np.r_[changes, len(values)])


def _kuhar_class_folders(raw_dir):
    candidates = [
        Path(path)
        for path in glob.glob(str(raw_dir / "**" / "*"), recursive=True)
        if Path(path).is_dir() and "trimmed" in Path(path).name.lower()
    ]
    if candidates:
        base = sorted(candidates, key=lambda path: len(path.parts))[0]
    elif any(folder.is_dir() and re.match(r"^\d+\.", folder.name) for folder in raw_dir.iterdir()):
        base = raw_dir
    else:
        raise FileNotFoundError(f"KU-HAR: no trimmed data or class folders under {raw_dir}")
    folders = {}
    for folder in base.rglob("*"):
        match = re.match(r"^(\d+)\.(.+)$", folder.name)
        if folder.is_dir() and match:
            folders[int(match.group(1))] = (match.group(2), folder)
    if sorted(folders) != list(range(18)):
        raise ValueError(f"KU-HAR: expected class folders 0 to 17, found {sorted(folders)}")
    return folders


def parse_kuhar(raw_dir, window):
    folders = _kuhar_class_folders(raw_dir)
    class_names = CLASS_NAMES["kuhar"]
    segments = []
    for label in range(18):
        name, folder = folders[label]
        if _letters(name)[:4] != _letters(class_names[label])[:4]:
            raise ValueError(f"KU-HAR: folder '{folder.name}' does not match class '{class_names[label]}'")
        files = sorted(folder.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"KU-HAR: no CSV files in {folder}")
        for path in files:
            subject = path.stem.split("_")[0]
            if not subject.isdigit():
                raise ValueError(f"KU-HAR: cannot read the subject id from {path.name}")
            try:
                values = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
            except ValueError:
                values = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2, skiprows=1)
            if values.shape[1] == 8:
                acc, gyro = values[:, 1:4], values[:, 5:8]
            elif values.shape[1] == 6:
                acc, gyro = values[:, 0:3], values[:, 3:6]
            else:
                raise ValueError(f"KU-HAR: {path} has {values.shape[1]} columns, expected 8 or 6")
            if not np.isfinite(values).all():
                raise ValueError(f"KU-HAR: {path} contains non-finite values")
            if values.shape[0] < window:
                continue
            segments.append({
                "subject": int(subject),
                "label": label,
                "data": {"acc": acc.T.astype(np.float32), "gyro": gyro.T.astype(np.float32)},
            })
    return segments


def _resample(signal, fs_in, fs_out, length):
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim == 1:
        signal = signal[:, None]
    if fs_in > fs_out:
        divisor = math.gcd(int(fs_in), int(fs_out))
        resampled = resample_poly(signal, int(fs_out) // divisor, int(fs_in) // divisor, axis=0)
    elif fs_in < fs_out:
        time_in = np.arange(signal.shape[0]) / fs_in
        time_out = np.arange(int(math.floor(signal.shape[0] * fs_out / fs_in))) / fs_out
        resampled = np.stack(
            [np.interp(time_out, time_in, signal[:, c]) for c in range(signal.shape[1])], 1
        )
    else:
        resampled = signal
    if resampled.shape[0] < length:
        raise ValueError(f"resampled length {resampled.shape[0]} is below {length}")
    return resampled[:length]


def parse_wesad(raw_dir, window):
    files = {}
    for path in glob.glob(str(raw_dir / "**" / "S*.pkl"), recursive=True):
        match = re.match(r"^S(\d+)\.pkl$", Path(path).name)
        if match:
            files[int(match.group(1))] = Path(path)
    if sorted(files) != WESAD_SUBJECTS:
        raise FileNotFoundError(f"WESAD: expected S2 to S17 without S12 under {raw_dir}, found {sorted(files)}")
    segments = []
    for subject in WESAD_SUBJECTS:
        with open(files[subject], "rb") as file:
            record = pickle.load(file, encoding="latin1")
        chest_signals, wrist_signals = record["signal"]["chest"], record["signal"]["wrist"]
        raw_labels = np.asarray(record["label"]).ravel()
        num_raw = raw_labels.shape[0]
        for name in WESAD_CHEST_SIGNALS:
            if np.asarray(chest_signals[name]).shape[0] != num_raw:
                raise ValueError(f"WESAD S{subject}: chest {name} and the labels differ in length")
        length = min(
            int(math.floor(num_raw / float(WESAD_LABEL_FS) * WESAD_FS)),
            *[
                int(math.floor(np.asarray(wrist_signals[name]).shape[0] * WESAD_FS / rate))
                for name, rate in WESAD_WRIST_RATES.items()
            ],
        )
        chest = np.concatenate(
            [_resample(chest_signals[name], WESAD_LABEL_FS, WESAD_FS, length) for name in WESAD_CHEST_SIGNALS], 1
        )
        wrist = np.concatenate(
            [_resample(wrist_signals[name], rate, WESAD_FS, length) for name, rate in WESAD_WRIST_RATES.items()], 1
        )
        if chest.shape[1] != 8 or wrist.shape[1] != 6:
            raise ValueError(f"WESAD S{subject}: expected 8 chest and 6 wrist channels")
        positions = (np.arange(length) * WESAD_LABEL_FS / WESAD_FS).astype(np.int64)
        labels = raw_labels[np.minimum(positions, num_raw - 1)]
        for start, end in _constant_runs(labels):
            label = int(labels[start])
            if label in (1, 2, 3) and end - start >= window:
                segments.append({
                    "subject": subject,
                    "label": label - 1,
                    "data": {
                        "chest": chest[start:end].T.astype(np.float32),
                        "wrist": wrist[start:end].T.astype(np.float32),
                    },
                })
    return segments


def parse_pamap2(raw_dir, window):
    files = {}
    for path in glob.glob(str(raw_dir / "**" / "Protocol" / "subject1*.dat"), recursive=True):
        match = re.match(r"^subject(\d+)\.dat$", Path(path).name)
        if match:
            files[int(match.group(1))] = Path(path)
    if not set(PAMAP2_SUBJECTS) <= set(files):
        raise FileNotFoundError(
            f"PAMAP2: expected Protocol/subject101.dat to subject108.dat under {raw_dir}, found {sorted(files)}"
        )
    label_of = {activity: index for index, activity in enumerate(PAMAP2_ACTIVITIES)}
    segments = []
    for subject in PAMAP2_SUBJECTS:
        frame = pd.read_csv(files[subject], sep=r"\s+", header=None)
        if frame.shape[1] != 54:
            raise ValueError(f"PAMAP2 {files[subject].name}: {frame.shape[1]} columns, expected 54")
        activities = frame.iloc[:, 1].to_numpy().astype(np.int64)
        signals = {}
        for modality, first in PAMAP2_BLOCKS.items():
            block = frame.iloc[:, [first + offset - 2 for offset in PAMAP2_OFFSETS]].astype(np.float64)
            if block.isna().all().any():
                raise ValueError(f"PAMAP2 subject{subject}: empty channel in {modality}")
            signals[modality] = block.interpolate(method="linear", axis=0).ffill().bfill().to_numpy()
        for start, end in _constant_runs(activities):
            activity = int(activities[start])
            if activity not in label_of:
                continue
            data = {
                modality: resample_poly(signal[start:end], 1, 2, axis=0).T.astype(np.float32)
                for modality, signal in signals.items()
            }
            if data["hand"].shape[1] >= window:
                segments.append({"subject": subject, "label": label_of[activity], "data": data})
    return segments


PARSERS = {"kuhar": parse_kuhar, "wesad": parse_wesad, "pamap2": parse_pamap2}
