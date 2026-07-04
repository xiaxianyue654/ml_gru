#!/bin/bash
set -e

echo "Creating Python virtual environment..."
python3 -m venv .venv

echo "Activating virtual environment..."
source .venv/bin/activate

echo "Upgrading pip..."
python -m pip install --upgrade pip

echo "Installing runtime dependencies..."
pip install -r requirements.txt

if [ -f "requirements-dev.txt" ]; then
  echo "Installing development dependencies..."
  pip install -r requirements-dev.txt
fi

echo "Environment setup complete."
echo "Activate with: source .venv/bin/activate"
