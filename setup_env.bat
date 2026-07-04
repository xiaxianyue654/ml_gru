@echo off
echo Creating Python virtual environment...
python -m venv .venv

echo Activating virtual environment...
call .venv\Scripts\activate.bat

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing runtime dependencies...
pip install -r requirements.txt

if exist requirements-dev.txt (
    echo Installing development dependencies...
    pip install -r requirements-dev.txt
)

echo Environment setup complete.
echo Activate with: .venv\Scripts\activate
