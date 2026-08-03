"""
Sepsis Early Warning Model Training Pipeline.

This module orchestrates data ingestion from SQLite, clinical time-series
imputation, patient-stratified dataset splitting, imbalanced class remediation,
multi-model training (Logistic Regression, Random Forest, PyTorch MLP), feature
importance analysis, and model serialization for deployment.
"""

import os
import sqlite3
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    recall_score, 
    precision_score, 
    f1_score, 
    precision_recall_curve, 
    auc
)
from imblearn.combine import SMOTEENN

# Configuration Constants
DB_PATH = os.path.join("data", "sepsis_hospital.db")
MODEL_DIR = "app"
RANDOM_STATE = 42

# Reproducibility Seeds
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


class SepsisMLP(nn.Module):
    """
    Multi-Layer Perceptron (MLP) for continuous sepsis probability estimation.
    
    Includes dense linear transformations, ReLU activations, dropout layers 
    for regularization against clinical noise, and a sigmoid output unit.
    """
    def __init__(self, input_dim: int):
        super(SepsisMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def load_data_from_sql(db_path: str = DB_PATH) -> pd.DataFrame:
    """
    Connects to SQLite database and extracts the engineered clinical view.
    
    Args:
        db_path (str): Filepath to local SQLite database.
        
    Returns:
        pd.DataFrame: Raw clinical feature dataset.
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(
            f"Database not found at '{db_path}'. Ensure database seed and feature generation scripts have executed."
        )

    print("[INFO] Connecting to SQLite database...")
    conn = sqlite3.connect(db_path)
    query = "SELECT * FROM v_engineered_icu_vitals;"
    df = pd.read_sql_query(query, conn)
    conn.close()

    print(f"[INFO] Data Ingestion Complete: {len(df):,} records loaded across {df['patient_id'].nunique():,} unique patients.\n")
    return df


def clean_and_impute_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Executes clinical time-series imputation pipeline:
    1. Patient-restricted 4-hour forward-fill to prevent data leakage across timelines.
    2. Population median fill for remaining structural missing values.
    """
    print("-" * 80)
    print("CLINICAL DATA PREPROCESSING AND IMPUTATION")
    print("-" * 80)
    
    df = df.sort_values(by=['patient_id', 'hour_idx']).reset_index(drop=True)
    non_impute_cols = ['patient_id', 'hour_idx', 'SepsisLabel']
    feature_cols = [c for c in df.columns if c not in non_impute_cols]

    print("[INFO] Applying 4-hour patient-bounded forward-fill (ffill)...")
    df[feature_cols] = df.groupby('patient_id')[feature_cols].transform(lambda x: x.ffill(limit=4))

    print("[INFO] Executing population median imputation for remaining missing entries...")
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())
    
    null_count = df[feature_cols].isnull().sum().sum()
    print(f"[SUCCESS] Imputation complete. Total remaining feature null values: {null_count}\n")
    return df


def patient_stratified_split(df: pd.DataFrame, test_size: float = 0.20, random_state: int = RANDOM_STATE):
    """
    Splits data at the unique patient level to prevent temporal data leakage 
    between training and evaluation cohorts.
    """
    print("-" * 80)
    print("PATIENT-STRATIFIED TRAIN/TEST SPLIT")
    print("-" * 80)
    
    unique_patients = df['patient_id'].unique()
    train_patients, test_patients = train_test_split(
        unique_patients, 
        test_size=test_size, 
        random_state=random_state
    )

    train_mask = df['patient_id'].isin(train_patients)
    test_mask = df['patient_id'].isin(test_patients)

    metadata_cols = ['patient_id', 'hour_idx', 'SepsisLabel']
    X_train = df.loc[train_mask].drop(columns=metadata_cols)
    X_test  = df.loc[test_mask].drop(columns=metadata_cols)
    y_train = df.loc[train_mask, 'SepsisLabel']
    y_test  = df.loc[test_mask, 'SepsisLabel']

    print(f"[INFO] Unique Patient Distribution: {len(train_patients):,} Train | {len(test_patients):,} Test (Held-Out)")
    print(f"[INFO] Row Distribution: X_train = {X_train.shape[0]:,} rows | X_test = {X_test.shape[0]:,} rows\n")
    return X_train, X_test, y_train, y_test


def remediate_imbalance_smoteenn(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = RANDOM_STATE):
    """
    Applies SMOTE-ENN (Synthetic Minority Over-sampling Technique + Edited Nearest Neighbors)
    strictly to the training split to balance target classes while filtering noisy boundary samples.
    """
    print("-" * 80)
    print("CLASS IMBALANCE REMEDIATION (SMOTE-ENN)")
    print("-" * 80)
    
    print("[INFO] Executing SMOTE-ENN resampling on training split...")
    smote_enn = SMOTEENN(random_state=random_state)
    X_resampled, y_resampled = smote_enn.fit_resample(X_train, y_train)
    
    counts = pd.Series(y_resampled).value_counts()
    print(f"[SUCCESS] Resampling Complete: Negative Class (0) = {counts.get(0, 0):,} | Positive Class (1) = {counts.get(1, 0):,}\n")
    return X_resampled, y_resampled


def train_all_models(X_train_resampled: pd.DataFrame, y_train_resampled: pd.Series, X_test: pd.DataFrame):
    """
    Trains Penalized Logistic Regression, Random Forest Classifier, and PyTorch Deep MLP.
    """
    print("-" * 80)
    print("MODEL TRAINING PHASE")
    print("-" * 80)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_resampled)
    X_test_scaled  = scaler.transform(X_test)

    print("[INFO] [1/3] Fitting Penalized Logistic Regression baseline...")
    lr_model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, n_jobs=-1)
    lr_model.fit(X_train_scaled, y_train_resampled)

    print("[INFO] [2/3] Fitting Random Forest Classifier ensemble...")
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1)
    rf_model.fit(X_train_resampled, y_train_resampled)

    print("[INFO] [3/3] Training PyTorch Deep Neural Network...")
    X_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y_train_resampled.values, dtype=torch.float32).unsqueeze(1)
    
    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=256, shuffle=True)
    
    nn_model = SepsisMLP(X_train_scaled.shape[1])
    criterion = nn.BCELoss()
    optimizer = optim.Adam(nn_model.parameters(), lr=0.001)

    nn_model.train()
    for epoch in range(1, 11):
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            loss = criterion(nn_model(batch_X), batch_y)
            loss.backward()
            optimizer.step()

    print("[SUCCESS] Model training complete across all architectures.\n")
    return lr_model, rf_model, nn_model, scaler, X_test_scaled


def analyze_feature_importance(rf_model: RandomForestClassifier, feature_names: list) -> pd.DataFrame:
    """
    Extracts and displays Gini feature importances to assess predictive signal.
    """
    print("-" * 80)
    print("FEATURE IMPORTANCE & INTERPRETABILITY ANALYSIS")
    print("-" * 80)

    importances = rf_model.feature_importances_
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False).reset_index(drop=True)

    print("Top 10 Predictive Features Identified by Random Forest:")
    print(importance_df.head(10).to_string(index=False))

    engineered = ['hr_volatility_3h', 'temp_trend_4h', 'shock_index']
    print("\nCustom SQL-Engineered Feature Rankings:")
    for feat in engineered:
        if feat in importance_df['Feature'].values:
            rank = importance_df[importance_df['Feature'] == feat].index[0] + 1
            score = importance_df.loc[importance_df['Feature'] == feat, 'Importance'].values[0]
            print(f"  * {feat:<20} | Rank: #{rank:<2} | Importance Score: {score:.4f}")

    print("\n[SUCCESS] Feature importance analysis completed.\n")
    return importance_df


def serialize_pipeline(rf_model, lr_model, nn_model, scaler, feature_names: list, model_dir: str = MODEL_DIR):
    """
    Serializes trained model objects, scaling artifacts, and metadata to disk.
    """
    print("-" * 80)
    print("PIPELINE SERIALIZATION & ARTIFACT EXPORT")
    print("-" * 80)

    os.makedirs(model_dir, exist_ok=True)

    rf_path = os.path.join(model_dir, 'sepsis_model.pkl')
    joblib.dump(rf_model, rf_path)
    print(f"[INFO] Exported Random Forest Model: '{rf_path}'")

    scaler_path = os.path.join(model_dir, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"[INFO] Exported StandardScaler:     '{scaler_path}'")

    features_path = os.path.join(model_dir, 'feature_names.pkl')
    joblib.dump(list(feature_names), features_path)
    print(f"[INFO] Exported Feature Metadata:   '{features_path}'")

    nn_path = os.path.join(model_dir, 'sepsis_nn.pth')
    torch.save(nn_model.state_dict(), nn_path)
    print(f"[INFO] Exported PyTorch Weights:    '{nn_path}'")

    print("\n[SUCCESS] All pipeline deployment artifacts successfully saved to 'app/' directory.\n")


if __name__ == "__main__":
    # Data Extraction & Imputation
    raw_df = load_data_from_sql()
    clean_df = clean_and_impute_data(raw_df)

    # Feature Metadata Isolation
    metadata_cols = ['patient_id', 'hour_idx', 'SepsisLabel']
    feature_names = [c for c in clean_df.columns if c not in metadata_cols]
    
    # Patient-Stratified Splitting
    X_train, X_test, y_train, y_test = patient_stratified_split(clean_df)

    # Training Resampling (SMOTE-ENN)
    X_train_resampled, y_train_resampled = remediate_imbalance_smoteenn(X_train, y_train)

    # Model Training
    lr_model, rf_model, nn_model, scaler, X_test_scaled = train_all_models(
        X_train_resampled, y_train_resampled, X_test
    )

    # Interpretability Analysis
    importance_df = analyze_feature_importance(rf_model, feature_names)

    # Artifact Serialization
    serialize_pipeline(rf_model, lr_model, nn_model, scaler, feature_names)