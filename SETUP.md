# Setup Guide for Driver Behavioral Scoring Project

## Quick Start

### 1. Activate Virtual Environment

**Windows (PowerShell):**
```powershell
# Navigate to project directory
Set-Location "e:\My Works\For other's\Harisai(CSE-1)Rclg\driver-behavioral-scoring"

# Activate venv (use cmd instead if PowerShell gives execution policy errors)
venv\Scripts\Activate.ps1

# Or use cmd directly:
venv\Scripts\activate.bat
```

**Windows (Command Prompt):**
```cmd
cd "e:\My Works\For other's\Harisai(CSE-1)Rclg\driver-behavioral-scoring"
venv\Scripts\activate.bat
```

### 2. Install Dependencies

Using the virtual environment Python directly:

```powershell
# Install core data science packages
.\venv\Scripts\pip.exe install numpy pandas scipy scikit-learn matplotlib seaborn plotly jupyter notebook

# Install XGBoost and LightGBM
.\venv\Scripts\pip.exe install xgboost lightgbm

# Install TensorFlow (for deep learning)
# Note: Remove 'tensorflow' if you only want CPU version
.\venv\Scripts\pip.exe install tensorflow

# Install PyTorch (for deep learning)
# For CPU only:
.\venv\Scripts\pip.exe install torch torchvision

# Install utilities
.\venv\Scripts\pip.exe install python-dotenv joblib tqdm scikit-plot imbalanced-learn
```

Or install everything at once:
```powershell
.\venv\Scripts\pip.exe install -r requirements.txt
```

### 3. Verify Installation

```powershell
.\venv\Scripts\python.exe -c "import pandas; import sklearn; import tensorflow; import torch; print('All packages installed!')"
```

### 4. Generate Sample Data

```powershell
.\venv\Scripts\python.exe src/data/loader.py
```

This will create `data/raw/sample_telematics_data.csv` for development.

### 5. Launch Jupyter Notebook

```powershell
.\venv\Scripts\jupyter.exe notebook
```

Then open `notebooks/00_data_exploration.py` to start exploring data.

## Project Structure Guide

- **src/data/** - Data loading, preprocessing, and pipeline
- **src/features/** - Feature engineering and extraction
- **src/models/** - Model training, evaluation, and deployment
- **src/evaluation/** - Metrics, cross-validation, analysis
- **src/utils/** - Helper functions and utilities
- **data/raw/** - Place your original telematics data here
- **data/processed/** - Cleaned and processed data
- **notebooks/** - Jupyter notebooks for exploration
- **models/** - Trained model files and weights
- **config/** - Configuration and hyperparameters
- **tests/** - Unit tests and validation

## Next Steps

1. **Prepare your data**: Load your actual telematics data into `data/raw/`
2. **Explore data**: Use the exploration notebook to understand patterns
3. **Feature engineering**: Implement domain-specific features in `src/features/`
4. **Model development**: Train and compare models in `src/models/`
5. **Evaluation**: Analyze results using `src/evaluation/`
6. **Deployment**: Package and deploy using `setup.py`

## Troubleshooting

### PowerShell Execution Policy Error
If you get "cannot be loaded because running scripts is disabled on this system":

```powershell
# Use Command Prompt instead
cmd.exe
cd "e:\My Works\For other's\Harisai(CSE-1)Rclg\driver-behavioral-scoring"
venv\Scripts\activate.bat
```

### Package Installation Issues
If pip install fails for specific packages:

1. Check your Python version matches requirements (>=3.8)
2. Update pip: `python -m pip install --upgrade pip`
3. Install problematic packages individually
4. For GPU support (PyTorch/TensorFlow), install CUDA-compatible versions

### Import Errors
If packages don't import after installation:

1. Verify virtual environment is activated
2. Check Python version: `python --version`
3. Reinstall the package: `pip install --force-reinstall package_name`
4. Clear pip cache: `pip install --no-cache-dir package_name`

## Development Workflow

```powershell
# Activate environment
.\venv\Scripts\activate.ps1

# Run sample data generation
python src/data/loader.py

# Run exploration notebook
jupyter notebook notebooks/

# Run tests
pytest tests/

# Code quality checks
black src/
flake8 src/
pylint src/
```

## Resources

- **NumPy & Pandas**: https://pandas.pydata.org/
- **Scikit-Learn**: https://scikit-learn.org/
- **TensorFlow**: https://tensorflow.org/
- **PyTorch**: https://pytorch.org/
- **XGBoost**: https://xgboost.readthedocs.io/
- **Jupyter**: https://jupyter.org/

## Notes

- Keep `data/raw/` for original data (don't modify)
- Use `data/processed/` for cleaned data and features
- Save trained models in `models/` with timestamps
- Document your experiments in notebooks
- Update `config/config.py` for hyperparameters
