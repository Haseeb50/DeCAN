import json

import numpy as np

from decan.data.datasets import CHANNELS, CLASS_NAMES
from decan.data.parsers import PARSERS

SPLITS = ["train", "val", "test"]


def assign_recordings(labels, fractions):
    rng = np.random.default_rng(0)
    assignment = np.zeros(len(labels), np.int64)
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        rng.shuffle(ids)
        num_test = int(round(fractions[2] * len(ids)))
        num_val = int(round(fractions[1] * len(ids)))
        if len(ids) >= 3:
            num_test, num_val = max(1, num_test), max(1, num_val)
        assignment[ids[:num_test]] = 2
        assignment[ids[num_test:num_test + num_val]] = 1
    return assignment


def split_bounds(length, fractions, assigned=None):
    if assigned is None:
        return [
            0,
            int(round(fractions[0] * length)),
            int(round((fractions[0] + fractions[1]) * length)),
            length,
        ]
    return [0] * (assigned + 1) + [length] * (3 - assigned)


def build_dataset(dataset, segments, dataset_config, split_config, output_dir):
    window, stride = dataset_config["window"], dataset_config["stride"]
    modalities = dataset_config["modalities"]
    split_by = dataset_config["split_by"]
    fractions = [split_config[name] for name in SPLITS]
    if abs(sum(fractions) - 1) > 1e-9:
        raise ValueError(f"split fractions must sum to 1, got {fractions}")
    if split_by not in ("time", "recording"):
        raise ValueError(f"split_by must be 'time' or 'recording', got '{split_by}'")

    assignment = None
    if split_by == "recording":
        assignment = assign_recordings(np.array([segment["label"] for segment in segments]), fractions)

    windows, segment_info = [], []
    for index, segment in enumerate(segments):
        shapes = [segment["data"][modality].shape for modality in modalities]
        if [shape[0] for shape in shapes] != [len(CHANNELS[dataset][modality]) for modality in modalities]:
            raise ValueError(f"{dataset}: unexpected channel count in segment {index}")
        if len({shape[1] for shape in shapes}) != 1:
            raise ValueError(f"{dataset}: modalities of segment {index} differ in length")
        length = shapes[0][1]
        bounds = split_bounds(length, fractions, None if assignment is None else int(assignment[index]))
        segment_info.append({
            "subject": int(segment["subject"]),
            "label": int(segment["label"]),
            "length": int(length),
            "bounds": bounds,
        })
        for part in range(3):
            start = bounds[part]
            while start + window <= bounds[part + 1]:
                windows.append((index, start, part))
                start += stride
    if not windows:
        raise ValueError(f"{dataset}: no windows could be cut")

    inputs = {
        modality: np.empty((len(windows), len(CHANNELS[dataset][modality]), window), np.float32)
        for modality in modalities
    }
    for row, (index, start, _) in enumerate(windows):
        for modality in modalities:
            inputs[modality][row] = segments[index]["data"][modality][:, start:start + window]
    labels = np.array([segments[index]["label"] for index, _, _ in windows], np.int64)
    subjects = np.array([segments[index]["subject"] for index, _, _ in windows], np.int64)
    parts = np.array([part for _, _, part in windows], np.int64)
    indices = {name: np.flatnonzero(parts == part).tolist() for part, name in enumerate(SPLITS)}
    for name in SPLITS:
        if not indices[name]:
            raise ValueError(f"{dataset}: the {name} split is empty")
    without_test = sorted(set(subjects.tolist()) - set(subjects[indices["test"]].tolist()))
    if without_test and split_by == "time":
        raise ValueError(f"{dataset}: subjects {without_test} have no test window")

    normalization = {}
    train = np.asarray(indices["train"])
    for modality in modalities:
        mean = inputs[modality][train].mean(axis=(0, 2), dtype=np.float64)
        std = np.maximum(inputs[modality][train].std(axis=(0, 2), dtype=np.float64), 1e-6)
        inputs[modality] -= mean[None, :, None].astype(np.float32)
        inputs[modality] /= std[None, :, None].astype(np.float32)
        normalization[modality] = {"mean": mean.tolist(), "std": std.tolist()}

    num_classes = len(CLASS_NAMES[dataset])
    meta = {
        "dataset": dataset,
        "modalities": modalities,
        "channels": {modality: CHANNELS[dataset][modality] for modality in modalities},
        "T": window,
        "stride": stride,
        "class_names": CLASS_NAMES[dataset],
        "n_classes": num_classes,
        "normalization": normalization,
        "n_windows": len(windows),
        "counts": {name: len(indices[name]) for name in SPLITS},
        "class_counts": {
            name: np.bincount(labels[indices[name]], minlength=num_classes).tolist() for name in SPLITS
        },
        "split_by": split_by,
        "subjects_without_test": without_test,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for modality in modalities:
        np.save(output_dir / f"X_{modality}.npy", inputs[modality])
    np.save(output_dir / "y.npy", labels)
    np.save(output_dir / "subject.npy", subjects)
    with open(output_dir / "split.json", "w") as file:
        json.dump({
            **indices,
            "win_segment": [index for index, _, _ in windows],
            "win_start": [start for _, start, _ in windows],
            "segments": segment_info,
        }, file)
    with open(output_dir / "meta.json", "w") as file:
        json.dump(meta, file, indent=1)
    return meta


def preprocess(dataset, config, paths, overwrite=False):
    output_dir = paths["processed"] / dataset
    if (output_dir / "meta.json").exists() and not overwrite:
        print(f"{output_dir} already exists; pass --overwrite to rebuild it")
        return
    raw_dir = paths["raw"] / dataset
    if not raw_dir.exists():
        raise SystemExit(f"{raw_dir} does not exist; see README.md for the data layout")
    dataset_config = config["datasets"][dataset]
    segments = PARSERS[dataset](raw_dir, dataset_config["window"])
    excluded = set(dataset_config.get("exclude_subjects") or [])
    segments = [segment for segment in segments if segment["subject"] not in excluded]
    meta = build_dataset(dataset, segments, dataset_config, config["split"], output_dir)
    counts = ", ".join(f"{name} {count}" for name, count in meta["counts"].items())
    print(f"{dataset}: {meta['n_windows']} windows ({counts}) written to {output_dir}")


def load_processed(paths, dataset):
    folder = paths["processed"] / dataset
    if not (folder / "meta.json").exists():
        raise SystemExit(f"{folder} is missing; run python scripts/preprocess_{dataset}.py first")
    with open(folder / "meta.json") as file:
        meta = json.load(file)
    with open(folder / "split.json") as file:
        split = json.load(file)
    inputs = {m: np.load(folder / f"X_{m}.npy", mmap_mode="r") for m in meta["modalities"]}
    labels = np.load(folder / "y.npy")
    for modality, values in inputs.items():
        expected = (meta["n_windows"], len(meta["channels"][modality]), meta["T"])
        if values.shape != expected:
            raise ValueError(f"{folder}/X_{modality}.npy has shape {values.shape}, expected {expected}")
    return {"inputs": inputs, "labels": labels, "split": split, "meta": meta}
