import csv
import json
import logging
import os
import platform
import sys

import numpy as np
import sklearn
import torch


def write_json(value, path, indent=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".partial{os.getpid()}")
    with open(partial, "w") as file:
        json.dump(value, file, indent=indent, default=float)
        file.flush()
        os.fsync(file.fileno())
    os.replace(partial, path)


def run_logger(run_dir):
    logger = logging.getLogger(str(run_dir))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "log.txt")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def append_rows(path, columns, rows):
    write_header = not path.exists()
    with open(path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore", restval="")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
        file.flush()
        os.fsync(file.fileno())


def truncate_rows(path, last_round):
    if not path.exists():
        return
    with open(path) as file:
        reader = csv.DictReader(file)
        columns, rows = reader.fieldnames, list(reader)
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(row for row in rows if int(row["round"]) <= last_round)


def environment_info():
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
