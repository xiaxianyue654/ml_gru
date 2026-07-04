from __future__ import annotations

import logging
import os
import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml


def load_config(config_path: Path | str) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ensure_directories(project_root: Path) -> None:
    for directory in [
        project_root / "data" / "raw",
        project_root / "data" / "processed",
        project_root / "models",
        project_root / "logs",
        project_root / "logs" / "tensorboard",
        project_root / "submissions",
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def save_pickle(obj: Any, path: Path | str) -> None:
    with Path(path).open("wb") as handle:
        pickle.dump(obj, handle)


def load_pickle(path: Path | str) -> Any:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def detect_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(0)})"
    if device.type == "mps":
        return "mps"
    return "cpu"


def setup_logger(log_path: Path | str, logger_name: str = "bike_forecast") -> logging.Logger:
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def mse_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.mean(np.square(diff)))


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["dteday"] = pd.to_datetime(result["dteday"])
    result["timestamp"] = result["dteday"] + pd.to_timedelta(result["hr"], unit="h")
    result = result.sort_values("timestamp").reset_index(drop=True)

    result["dayofyear"] = result["timestamp"].dt.dayofyear
    result["is_weekend"] = result["weekday"].isin([0, 6]).astype(int)

    result["hour_sin"] = np.sin(2 * np.pi * result["hr"] / 24.0)
    result["hour_cos"] = np.cos(2 * np.pi * result["hr"] / 24.0)
    result["weekday_sin"] = np.sin(2 * np.pi * result["weekday"] / 7.0)
    result["weekday_cos"] = np.cos(2 * np.pi * result["weekday"] / 7.0)
    result["month_sin"] = np.sin(2 * np.pi * result["mnth"] / 12.0)
    result["month_cos"] = np.cos(2 * np.pi * result["mnth"] / 12.0)
    result["doy_sin"] = np.sin(2 * np.pi * result["dayofyear"] / 366.0)
    result["doy_cos"] = np.cos(2 * np.pi * result["dayofyear"] / 366.0)
    return result


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def cpu_num_workers(requested: int) -> int:
    cpu_count = os.cpu_count() or 1
    return max(0, min(requested, cpu_count))
