"""
Starter notebook for data exploration
Run this after loading your telematics data
"""

# %% Load libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)

# %% Load data
# Edit the path to point to your actual data file
data_path = Path("../data/raw/sample_telematics_data.csv")

if not data_path.exists():
    print(f"Data file not found at {data_path}")
    print("Please place your telematics data in data/raw/")
else:
    df = pd.read_csv(data_path)
    print(f"Data loaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())

# %% Data info and statistics
print("\nData Info:")
print(df.info())
print("\nBasic Statistics:")
print(df.describe())

# %% Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# %% Visualize target variable distribution
if "behavioral_score" in df.columns:
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.hist(df["behavioral_score"], bins=30, edgecolor="black")
    plt.xlabel("Behavioral Score")
    plt.ylabel("Frequency")
    plt.title("Distribution of Driver Behavioral Scores")
    
    plt.subplot(1, 2, 2)
    plt.boxplot(df["behavioral_score"])
    plt.ylabel("Behavioral Score")
    plt.title("Boxplot of Behavioral Scores")
    
    plt.tight_layout()
    plt.show()

# %% Correlation analysis
numeric_cols = df.select_dtypes(include=[np.number]).columns
plt.figure(figsize=(10, 8))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", center=0)
plt.title("Correlation Matrix of Numeric Features")
plt.tight_layout()
plt.show()

# %% Feature analysis
# Customize based on your actual feature columns
feature_cols = [col for col in df.columns if col not in ["timestamp", "driver_id", "behavioral_score"]]

if len(feature_cols) > 0:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    for idx, col in enumerate(feature_cols[:4]):
        ax = axes[idx // 2, idx % 2]
        ax.hist(df[col], bins=30, edgecolor="black")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
        ax.set_title(f"Distribution of {col}")
    
    plt.tight_layout()
    plt.show()

print("\n✓ Exploration notebook complete!")
