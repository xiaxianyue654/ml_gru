# Bike Sharing Forecast

An end-to-end GRU forecasting project for hourly bike-sharing demand prediction. The pipeline covers preprocessing, sliding-window sequence construction, training, validation, checkpointing, and autoregressive test inference.

## Project Layout

```text
bike_sharing_forecast/
|-- .venv/
|-- data/
|   |-- raw/
|   |-- processed/
|-- src/
|-- models/
|-- logs/
|   |-- tensorboard/
|-- submissions/
|-- config.yaml
|-- requirements.txt
|-- requirements-dev.txt
|-- setup_env.sh
|-- setup_env.bat
|-- run_pipeline.py
|-- .gitignore
`-- README.md
```

## Quick Start

### 1. Environment

Python 3.9+ is recommended.

Linux/Mac:

```bash
bash setup_env.sh
source .venv/bin/activate
```

Windows:

```bat
setup_env.bat
.venv\Scripts\activate
```

### 2. Data

Preferred location:

```text
data/raw/train.csv
data/raw/test.csv
```

This project also supports the current repository layout and will fall back to:

```text
data-bike/train.csv
data-bike/test.csv
```

### 3. Run The Full Pipeline

```bash
python run_pipeline.py
```

### 4. Outputs

- Submission file: `submissions/submission.csv`
- Best checkpoint: `models/best_model.pth`
- Latest checkpoint: `models/checkpoint_latest.pth`
- Training log: `logs/training.log`

### 5. Train Only

```bash
python -m src.train --config config.yaml
```

### 6. Predict Only

```bash
python -m src.predict --config config.yaml --model_path models/best_model.pth --output submissions/submission.csv
```

### 7. TensorBoard

```bash
tensorboard --logdir logs/tensorboard
```

## Feature Engineering

The preprocessing module builds:

- calendar/time features from `dteday` and `hr`
- cyclical encodings for hour, weekday, month, and day-of-year
- exogenous weather and holiday features
- optional lag features `lag_1` and `lag_24`
- standardized feature tensors and sliding-window sequences

## Notes

- Validation is split chronologically to avoid leakage.
- Test inference is autoregressive so lag features remain available during forecasting.
- All paths are handled with `pathlib.Path`.
- Device detection covers CUDA, MPS, and CPU.
