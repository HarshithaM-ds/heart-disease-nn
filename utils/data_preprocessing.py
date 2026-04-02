"""
TEAM AKH - Data Preprocessing
Handles UCI Cleveland Heart Disease Dataset
"""

import numpy as np
import pandas as pd
from collections import Counter


FEATURE_NAMES = [
    'age', 'sex', 'cp', 'trestbps', 'chol',
    'fbs', 'restecg', 'thalach', 'exang',
    'oldpeak', 'slope', 'ca', 'thal'
]

FEATURE_DESCRIPTIONS = {
    'age':      'Age (years)',
    'sex':      'Sex (1=Male, 0=Female)',
    'cp':       'Chest Pain Type (0-3)',
    'trestbps': 'Resting Blood Pressure (mmHg)',
    'chol':     'Serum Cholesterol (mg/dl)',
    'fbs':      'Fasting Blood Sugar > 120 mg/dl',
    'restecg':  'Resting ECG Results (0-2)',
    'thalach':  'Max Heart Rate Achieved',
    'exang':    'Exercise Induced Angina',
    'oldpeak':  'ST Depression (Exercise vs Rest)',
    'slope':    'Slope of Peak Exercise ST',
    'ca':       'Major Vessels Colored by Fluoroscopy',
    'thal':     'Thalassemia (3=Normal, 6=Fixed, 7=Reversible)'
}


def load_data(filepath=None):
    """
    Load UCI Cleveland Heart Disease Dataset.
    If filepath is None, downloads from UCI or uses synthetic fallback.
    """
    if filepath:
        try:
            df = pd.read_csv(filepath, header=None)
            print(f"✅ Loaded dataset from {filepath}")
        except Exception as e:
            print(f"⚠️  Could not load file: {e}\n   Generating synthetic dataset...")
            return _generate_synthetic_data()
    else:
        try:
            url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
                   "heart-disease/processed.cleveland.data")
            df = pd.read_csv(url, header=None)
            print("✅ Downloaded Cleveland Heart Disease Dataset from UCI")
        except Exception:
            print("⚠️  UCI download failed. Generating realistic synthetic dataset...")
            return _generate_synthetic_data()

    df.columns = FEATURE_NAMES + ['target']
    return df


def _generate_synthetic_data(n_samples=303, random_state=42):
    """
    Generate a realistic synthetic dataset that mimics Cleveland statistics.
    Used as fallback when UCI dataset is unavailable.
    """
    np.random.seed(random_state)
    n = n_samples

    # Healthy patients (target=0)
    n0 = n // 2
    # High-risk patients (target=1)
    n1 = n - n0

    def make_group(size, high_risk):
        age      = np.random.normal(52 if not high_risk else 57, 9, size).clip(29, 77)
        sex      = np.random.choice([0, 1], size, p=[0.35, 0.65] if high_risk else [0.45, 0.55])
        cp       = np.random.choice([0,1,2,3], size,
                                     p=[0.47,0.17,0.28,0.08] if not high_risk else [0.23,0.11,0.17,0.49])
        trestbps = np.random.normal(129 if not high_risk else 134, 17, size).clip(94, 200)
        chol     = np.random.normal(243, 52, size).clip(126, 564)
        fbs      = np.random.choice([0, 1], size, p=[0.85, 0.15])
        restecg  = np.random.choice([0,1,2], size, p=[0.50,0.01,0.49])
        thalach  = np.random.normal(158 if not high_risk else 139, 23, size).clip(71, 202)
        exang    = np.random.choice([0, 1], size, p=[0.68, 0.32] if not high_risk else [0.34, 0.66])
        oldpeak  = np.abs(np.random.normal(0.6 if not high_risk else 1.6, 1.0, size)).clip(0, 6.2)
        slope    = np.random.choice([0,1,2], size, p=[0.07,0.47,0.46] if not high_risk else [0.07,0.69,0.24])
        ca       = np.random.choice([0,1,2,3], size, p=[0.72,0.14,0.08,0.06] if not high_risk else [0.38,0.28,0.20,0.14])
        thal     = np.random.choice([3,6,7], size, p=[0.87,0.06,0.07] if not high_risk else [0.41,0.09,0.50])
        target   = np.ones(size, dtype=int) if high_risk else np.zeros(size, dtype=int)

        return np.column_stack([age, sex, cp, trestbps, chol, fbs,
                                 restecg, thalach, exang, oldpeak, slope, ca, thal, target])

    data = np.vstack([make_group(n0, False), make_group(n1, True)])
    np.random.shuffle(data)

    df = pd.DataFrame(data, columns=FEATURE_NAMES + ['target'])
    # Replace '?' with NaN for consistency
    df = df.astype(float)
    print(f"✅ Generated synthetic dataset: {len(df)} samples")
    return df


def preprocess(df, test_size=0.2, val_size=0.1, random_state=42):
    """
    Full preprocessing pipeline:
      1. Handle missing values
      2. Binarize target (0 = Low Risk, 1 = High Risk)
      3. Train / Val / Test split
      4. Min-Max normalization (fit on train only)
    """
    df = df.copy()

    # Replace '?' strings (UCI format) with NaN
    df.replace('?', np.nan, inplace=True)
    df = df.astype(float)

    print(f"\n📊 Dataset shape      : {df.shape}")
    print(f"   Missing values    : {df.isnull().sum().sum()}")

    # Fill missing values with column median
    for col in df.columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    # Binarize target: 0 = No disease, 1 = Disease (any severity)
    df['target'] = (df['target'] > 0).astype(int)

    dist = Counter(df['target'].tolist())
    print(f"   Class distribution: Low Risk={dist[0]}, High Risk={dist[1]}")

    X = df[FEATURE_NAMES].values.astype(float)
    y = df['target'].values.astype(float)

    # Shuffle
    np.random.seed(random_state)
    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]

    # Split sizes
    n       = len(X)
    n_test  = int(n * test_size)
    n_val   = int(n * val_size)
    n_train = n - n_test - n_val

    X_train = X[:n_train];  y_train = y[:n_train]
    X_val   = X[n_train:n_train+n_val];  y_val = y[n_train:n_train+n_val]
    X_test  = X[n_train+n_val:];  y_test = y[n_train+n_val:]

    # Min-Max normalization (fit on train only)
    X_min = X_train.min(axis=0)
    X_max = X_train.max(axis=0)
    rng   = np.where(X_max - X_min == 0, 1, X_max - X_min)

    X_train = (X_train - X_min) / rng
    X_val   = (X_val   - X_min) / rng
    X_test  = (X_test  - X_min) / rng

    print(f"\n📂 Split sizes:")
    print(f"   Train : {X_train.shape[0]} samples")
    print(f"   Val   : {X_val.shape[0]} samples")
    print(f"   Test  : {X_test.shape[0]} samples")

    scaler_params = {'min': X_min, 'max': X_max, 'range': rng}
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler_params
