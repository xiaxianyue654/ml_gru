from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from src.model import GRURegressor
    from src.utils import (
        cpu_num_workers,
        describe_device,
        detect_device,
        ensure_directories,
        get_project_root,
        load_config,
        mse_score,
        set_seed,
        setup_logger,
    )
else:
    from .model import GRURegressor
    from .utils import (
        cpu_num_workers,
        describe_device,
        detect_device,
        ensure_directories,
        get_project_root,
        load_config,
        mse_score,
        set_seed,
        setup_logger,
    )


def load_processed_arrays(processed_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_sequences = np.load(processed_dir / "train_sequences.npy")
    train_labels = np.load(processed_dir / "train_labels.npy")
    val_sequences = np.load(processed_dir / "val_sequences.npy")
    val_labels = np.load(processed_dir / "val_labels.npy")
    return train_sequences, train_labels, val_sequences, val_labels


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            outputs = model(features)
            loss = criterion(outputs, labels)
            losses.append(float(loss.item()))
            predictions.append(outputs.cpu().numpy())
            targets.append(labels.cpu().numpy())

    y_pred = np.concatenate(predictions) if predictions else np.array([], dtype=np.float32)
    y_true = np.concatenate(targets) if targets else np.array([], dtype=np.float32)
    return float(np.mean(losses)), mse_score(y_true, y_pred)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the GRU forecasting model.")
    parser.add_argument("--config", default="config.yaml", help="Path to config file.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint.")
    args = parser.parse_args()

    project_root = get_project_root()
    ensure_directories(project_root)

    config = load_config(Path(args.config))
    set_seed(int(config["train"]["seed"]))

    logger = setup_logger(project_root / "logs" / "training.log", logger_name="train")
    device = detect_device()
    logger.info("Using device: %s", describe_device(device))

    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    tb_dir = project_root / "logs" / "tensorboard"

    train_sequences, train_labels, val_sequences, val_labels = load_processed_arrays(processed_dir)

    train_dataset = TensorDataset(
        torch.tensor(train_sequences, dtype=torch.float32),
        torch.tensor(train_labels, dtype=torch.float32),
    )
    val_dataset = TensorDataset(
        torch.tensor(val_sequences, dtype=torch.float32),
        torch.tensor(val_labels, dtype=torch.float32),
    )

    num_workers = cpu_num_workers(int(config["data"]["num_workers"]))
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["data"]["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(config["data"]["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    model = GRURegressor(
        input_size=train_sequences.shape[-1],
        hidden_size=int(config["model"]["gru_hidden_size"]),
        num_layers=int(config["model"]["gru_num_layers"]),
        bidirectional=bool(config["model"]["bidirectional"]),
        dropout=float(config["model"]["dropout"]),
        fc_dims=[int(dim) for dim in config["model"]["fc_dims"]],
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=float(config["train"]["learning_rate"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )
    criterion = nn.MSELoss()
    writer = SummaryWriter(log_dir=str(tb_dir))

    start_epoch = 0
    best_val_mse = float("inf")
    patience = 0
    latest_checkpoint = models_dir / "checkpoint_latest.pth"
    best_model_path = models_dir / "best_model.pth"

    if args.resume and latest_checkpoint.exists():
        checkpoint = torch.load(latest_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_mse = float(checkpoint["best_val_mse"])
        patience = int(checkpoint.get("patience", 0))
        logger.info("Resumed training from epoch %d.", start_epoch)

    epochs = int(config["train"]["epochs"])
    grad_clip_norm = float(config["train"]["grad_clip_norm"])
    early_stop_patience = int(config["train"]["early_stop_patience"])
    log_interval = int(config["train"]["log_interval"])
    save_checkpoint = bool(config["train"]["save_checkpoint"])

    for epoch in range(start_epoch, epochs):
        model.train()
        batch_losses: list[float] = []

        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False)
        for features, labels in progress:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

            batch_losses.append(float(loss.item()))
            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = float(np.mean(batch_losses))
        val_loss, val_mse = evaluate(model, val_loader, criterion, device)

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("metric/val_mse", val_mse, epoch)

        should_log = (epoch + 1) % log_interval == 0 or epoch == 0 or epoch == epochs - 1
        if should_log:
            logger.info(
                "Epoch %d/%d | train_loss=%.6f | val_loss=%.6f | val_mse=%.6f",
                epoch + 1,
                epochs,
                train_loss,
                val_loss,
                val_mse,
            )

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            patience = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "input_size": train_sequences.shape[-1],
                    "best_val_mse": best_val_mse,
                },
                best_model_path,
            )
            logger.info("Saved new best model with val_mse=%.6f", best_val_mse)
        else:
            patience += 1

        if save_checkpoint:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_val_mse": best_val_mse,
                    "patience": patience,
                    "config": config,
                },
                latest_checkpoint,
            )

        if patience >= early_stop_patience:
            logger.info("Early stopping triggered at epoch %d.", epoch + 1)
            break

    writer.close()
    logger.info("Training completed. Best validation MSE: %.6f", best_val_mse)


if __name__ == "__main__":
    main()
