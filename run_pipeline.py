#!/usr/bin/env python3
"""
Run the full bike-sharing forecasting pipeline:
preprocess -> train -> predict.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def check_virtual_env() -> None:
    in_venv = hasattr(sys, "real_prefix") or (
        hasattr(sys, "base_prefix") and sys.base_prefix != sys.prefix
    )
    if in_venv:
        print(f"Virtual environment detected: {sys.prefix}")
        return

    print("Warning: no active virtual environment detected.")
    print("Recommended:")
    print("  source .venv/bin/activate   (Linux/Mac)")
    print("  .venv\\Scripts\\activate      (Windows)")
    response = input("Continue anyway? [y/N]: ").strip().lower()
    if response != "y":
        raise SystemExit(1)


def run_module(module_name: str, description: str, config_path: Path) -> None:
    print("\n" + "=" * 60)
    print(f"Running: {description}")
    print("=" * 60)
    result = subprocess.run(
        [sys.executable, "-m", module_name, "--config", str(config_path)],
        check=False,
    )
    if result.returncode != 0:
        print(f"{description} failed.")
        raise SystemExit(result.returncode)
    print(f"{description} finished successfully.")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    config_path = project_root / "config.yaml"

    check_virtual_env()

    for directory in [
        project_root / "models",
        project_root / "logs",
        project_root / "logs" / "tensorboard",
        project_root / "submissions",
        project_root / "data" / "processed",
        project_root / "data" / "raw",
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    try:
        run_module("src.data_loader", "Data preprocessing and sequence generation", config_path)
        run_module("src.train", "Model training", config_path)
        run_module("src.predict", "Test-set inference and submission export", config_path)

        print("\nPipeline completed.")
        print(f"Submission: {project_root / 'submissions' / 'submission.csv'}")
        print(f"Training log: {project_root / 'logs' / 'training.log'}")
    except KeyboardInterrupt:
        print("\nExecution interrupted by user.")
        raise SystemExit(1)
