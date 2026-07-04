from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from src.data_loader import build_feature_frame, load_raw_datasets
    from src.model import GRURegressor
    from src.utils import (
        describe_device,
        detect_device,
        ensure_directories,
        get_project_root,
        load_config,
        load_pickle,
        setup_logger,
    )
else:
    from .data_loader import build_feature_frame, load_raw_datasets
    from .model import GRURegressor
    from .utils import (
        describe_device,
        detect_device,
        ensure_directories,
        get_project_root,
        load_config,
        load_pickle,
        setup_logger,
    )


def assemble_feature_row(
    base_row: pd.Series,
    feature_columns: list[str],
    use_lag_features: bool,
    lag_1: float,
    lag_24: float,
) -> pd.DataFrame:
    row_data = {column: float(base_row[column]) for column in feature_columns if column in base_row.index}
    if use_lag_features:
        row_data["lag_1"] = float(lag_1)
        row_data["lag_24"] = float(lag_24)
    return pd.DataFrame([[row_data[column] for column in feature_columns]], columns=feature_columns)


def run_autoregressive_inference(
    model: GRURegressor,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    scaler_bundle: dict,
    device: torch.device,
) -> np.ndarray:
    scaler = scaler_bundle["scaler"]
    feature_columns = scaler_bundle["feature_columns"]
    lookback = int(scaler_bundle["lookback"])
    use_lag_features = bool(scaler_bundle["use_lag_features"])
    target_fill_value = float(scaler_bundle["target_fill_value"])

    combined_df = pd.concat([train_df, test_df], ignore_index=True, sort=False)
    combined_base = build_feature_frame(
        combined_df,
        use_lag_features=False,
    )

    total_length = len(combined_df)
    train_length = len(train_df)
    history_targets = np.full(total_length, np.nan, dtype=np.float32)
    history_targets[:train_length] = train_df["cnt"].to_numpy(dtype=np.float32)

    feature_history: list[np.ndarray] = []
    for idx in range(train_length):
        lag_1 = history_targets[idx - 1] if idx - 1 >= 0 else target_fill_value
        lag_24 = history_targets[idx - 24] if idx - 24 >= 0 else target_fill_value
        raw_row = assemble_feature_row(
            combined_base.iloc[idx],
            feature_columns,
            use_lag_features,
            lag_1=float(lag_1),
            lag_24=float(lag_24),
        )
        scaled_row = scaler.transform(raw_row).astype(np.float32)[0]
        feature_history.append(scaled_row)

    predictions: list[float] = []
    model.eval()
    with torch.no_grad():
        for idx in range(train_length, total_length):
            sequence = np.asarray(feature_history[idx - lookback : idx], dtype=np.float32)
            inputs = torch.tensor(sequence[None, :, :], dtype=torch.float32, device=device)
            prediction = float(model(inputs).item())
            prediction = max(prediction, 0.0)
            predictions.append(prediction)
            history_targets[idx] = prediction

            lag_1 = history_targets[idx - 1] if idx - 1 >= 0 else target_fill_value
            lag_24 = history_targets[idx - 24] if idx - 24 >= 0 else target_fill_value
            raw_row = assemble_feature_row(
                combined_base.iloc[idx],
                feature_columns,
                use_lag_features,
                lag_1=float(lag_1),
                lag_24=float(lag_24),
            )
            scaled_row = scaler.transform(raw_row).astype(np.float32)[0]
            feature_history.append(scaled_row)

    return np.asarray(predictions, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate bike-sharing predictions.")
    parser.add_argument("--config", default="config.yaml", help="Path to config file.")
    parser.add_argument("--model_path", default="models/best_model.pth", help="Trained model path.")
    parser.add_argument("--output", default=None, help="Submission output path.")
    args = parser.parse_args()

    project_root = get_project_root()
    ensure_directories(project_root)
    config = load_config(Path(args.config))
    logger = setup_logger(project_root / "logs" / "training.log", logger_name="predict")

    device = detect_device()
    logger.info("Using device: %s", describe_device(device))

    scaler_bundle = load_pickle(project_root / "data" / "processed" / "scaler_params.pkl")
    train_df, test_df = load_raw_datasets(project_root)
    train_df = train_df.sort_values(["dteday", "hr", "ID"]).reset_index(drop=True)
    test_df = test_df.sort_values(["dteday", "hr", "ID"]).reset_index(drop=True)

    model_path = Path(args.model_path)
    if not model_path.is_absolute():
        model_path = project_root / model_path

    checkpoint = torch.load(model_path, map_location=device)
    model = GRURegressor(
        input_size=int(checkpoint["input_size"]),
        hidden_size=int(config["model"]["gru_hidden_size"]),
        num_layers=int(config["model"]["gru_num_layers"]),
        bidirectional=bool(config["model"]["bidirectional"]),
        dropout=float(config["model"]["dropout"]),
        fc_dims=[int(dim) for dim in config["model"]["fc_dims"]],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])

    predictions = run_autoregressive_inference(model, train_df, test_df, scaler_bundle, device)
    output_name = args.output or config["predict"]["output_file"]
    output_path = Path(output_name)
    if not output_path.is_absolute():
        output_path = (
            project_root / "submissions" / output_path.name
            if output_path.parent == Path(".")
            else project_root / output_path
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    submission = pd.DataFrame(
        {
            "ID": test_df["ID"].to_numpy(),
            "cnt": predictions,
        }
    )
    submission.to_csv(output_path, index=False)
    logger.info("Saved predictions to %s", output_path)


if __name__ == "__main__":
    main()
