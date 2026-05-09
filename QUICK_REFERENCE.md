# Quick Reference Card

## Activation Command (Copy & Paste)

**PowerShell:**
```powershell
Set-Location "e:\My Works\For other's\Harisai(CSE-1)Rclg\driver-behavioral-scoring"; .\venv\Scripts\Activate.ps1
```

**Command Prompt:**
```cmd
cd "e:\My Works\For other's\Harisai(CSE-1)Rclg\driver-behavioral-scoring" && venv\Scripts\activate.bat
```

## Essential Commands (After Activation)

```powershell
# View your sample data
python src/data/loader.py

# Start Jupyter (data exploration)
jupyter notebook

# Install more packages
pip install tensorflow
pip install pytorch

# List installed packages
pip list

# Run your training script
python src/models/train.py

# Run tests
pytest tests/

# Code formatting
black src/
```

## File Locations

| What | Location |
|------|----------|
| Sample Data | `data/raw/sample_telematics_data.csv` |
| Configuration | `config/config.py` |
| Data Loader | `src/data/loader.py` |
| Model Training | `src/models/` |
| Notebooks | `notebooks/` |
| Trained Models | `models/` |
| Reports | `reports/` |

## Key Python Imports

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
```

## Sample Data Columns

```
timestamp, driver_id, latitude, longitude, speed
acceleration, deceleration, engine_rpm, fuel_consumption
brake_pedal, throttle_position, cornering_force
behavioral_score (target)
```

## Development Phases

1. **Exploration**: Load data, visualize, understand patterns
2. **Engineering**: Create features from raw telematics
3. **Modeling**: Train and compare ML models
4. **Evaluation**: Measure performance (MAE, RMSE, R²)
5. **Optimization**: Tune hyperparameters
6. **Deployment**: Package and deploy solution

## Virtual Environment Location

```
e:\My Works\For other's\Harisai(CSE-1)Rclg\driver-behavioral-scoring\venv\
```

Everything is self-contained - easy to move or delete! 🎯
