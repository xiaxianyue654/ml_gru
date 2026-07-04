from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from src.utils import (
        add_time_features,
        ensure_directories,
        get_project_root,
        load_config,
        save_pickle,
        setup_logger,
    )
else:
    from .utils import (
        add_time_features,
        ensure_directories,
        get_project_root,
        load_config,
        save_pickle,
        setup_logger,
    )


BASE_FEATURE_COLUMNS = [
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
]


def resolve_raw_data_paths(project_root: Path) -> tuple[Path, Path]:
    preferred_train = project_root / "data" / "raw" / "train.csv"
    preferred_test = project_root / "data" / "raw" / "test.csv"
    if preferred_train.exists() and preferred_test.exists():
        return preferred_train, preferred_test

    fallback_train = project_root / "data-bike" / "train.csv"
    fallback_test = project_root / "data-bike" / "test.csv"
    if fallback_train.exists() and fallback_test.exists():
        return fallback_train, fallback_test

    raise FileNotFoundError(
        "Could not find train.csv/test.csv in data/raw/ or data-bike/."
    )


def load_raw_datasets(project_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_path, test_path = resolve_raw_data_paths(project_root)
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def build_feature_frame(
    df: pd.DataFrame,
    use_lag_features: bool,
    target_series: pd.Series | None = None,
    target_fill_value: float | None = None,
) -> pd.DataFrame:
    enriched = add_time_features(df)
    feature_frame = enriched[BASE_FEATURE_COLUMNS].copy()

    if use_lag_features:
        if target_series is None:
            lag_source = pd.Series(np.nan, index=feature_frame.index, dtype=float)
        else:
            lag_source = pd.Series(target_series).reset_index(drop=True).astype(float)

        fill_value = float(
            target_fill_value
            if target_fill_value is not None
            else np.nanmean(lag_source.to_numpy(dtype=float))
        )
        if np.isnan(fill_value):
            fill_value = 0.0

        feature_frame["lag_1"] = lag_source.shift(1).fillna(fill_value)
        feature_frame["lag_24"] = lag_source.shift(24).fillna(fill_value)

    return feature_frame


def create_sequences(
    features: np.ndarray,
    labels: np.ndarray,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sequences: list[np.ndarray] = []
    targets: list[float] = []
    label_indices: list[int] = []

    for idx in range(lookback, len(features)):
        sequences.append(features[idx - lookback : idx])
        targets.append(float(labels[idx]))
        label_indices.append(idx)

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(label_indices, dtype=np.int64),
    )


def create_test_sequences(
    combined_features: np.ndarray,
    train_length: int,
    test_length: int,
    lookback: int,
) -> np.ndarray:
    sequences: list[np.ndarray] = []
    for idx in range(train_length, train_length + test_length):
        sequences.append(combined_features[idx - lookback : idx])
    return np.asarray(sequences, dtype=np.float32)


def preprocess(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    ensure_directories(project_root)
    processed_dir = project_root / "data" / "processed"

    train_df, test_df = load_raw_datasets(project_root)
    train_df = train_df.sort_values(["dteday", "hr", "ID"]).reset_index(drop=True)
    test_df = test_df.sort_values(["dteday", "hr", "ID"]).reset_index(drop=True)

    lookback = int(config["data"]["lookback"])
    train_ratio = float(config["data"]["train_ratio"])
    use_lag_features = bool(config["model"]["use_lag_features"])

    target_series = train_df["cnt"].astype(float).reset_index(drop=True)
    target_fill_value = float(target_series.mean())

    train_features = build_feature_frame(
        train_df,
        use_lag_features=use_lag_features,
        target_series=target_series,
        target_fill_value=target_fill_value,
    )
    test_features = build_feature_frame(
        test_df,
        use_lag_features=use_lag_features,
        target_series=None,
        target_fill_value=target_fill_value,
    )

    feature_columns = train_features.columns.tolist()
    split_idx = int(len(train_df) * train_ratio)
    split_idx = max(lookback + 1, min(split_idx, len(train_df) - 1))

    scaler = StandardScaler()
    scaler.fit(train_features.iloc[:split_idx])

    train_scaled = scaler.transform(train_features)
    test_scaled = scaler.transform(test_features)
    combined_scaled = np.concatenate([train_scaled, test_scaled], axis=0)

    all_sequences, all_labels, label_indices = create_sequences(
        train_scaled,
        target_series.to_numpy(dtype=np.float32),
        lookback,
    )

    train_mask = label_indices < split_idx
    val_mask = ~train_mask

    train_sequences = all_sequences[train_mask]
    train_labels = all_labels[train_mask]
    val_sequences = all_sequences[val_mask]
    val_labels = all_labels[val_mask]
    test_sequences = create_test_sequences(
        combined_scaled,
        train_length=len(train_df),
        test_length=len(test_df),
        lookback=lookback,
    )

    np.save(processed_dir / "train_sequences.npy", train_sequences)
    np.save(processed_dir / "train_labels.npy", train_labels)
    np.save(processed_dir / "val_sequences.npy", val_sequences)
    np.save(processed_dir / "val_labels.npy", val_labels)
    np.save(processed_dir / "test_sequences.npy", test_sequences)

    save_pickle(feature_columns, processed_dir / "feature_columns.pkl")
    save_pickle(
        {
            "scaler": scaler,
            "target_fill_value": target_fill_value,
            "feature_columns": feature_columns,
            "lookback": lookback,
            "use_lag_features": use_lag_features,
            "train_length": len(train_df),
        },
        processed_dir / "scaler_params.pkl",
    )

    return {
        "train_sequences": train_sequences.shape,
        "val_sequences": val_sequences.shape,
        "test_sequences": test_sequences.shape,
        "feature_count": len(feature_columns),
        "split_idx": split_idx,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess bike-sharing data.")
    parser.add_argument("--config", default="config.yaml", help="Path to config file.")
    args = parser.parse_args()

    project_root = get_project_root()
    ensure_directories(project_root)
    config = load_config(Path(args.config))
    logger = setup_logger(project_root / "logs" / "training.log", logger_name="preprocess")
    stats = preprocess(config, project_root)
    logger.info("Preprocessing finished: %s", stats)


if __name__ == "__main__":
    main()
