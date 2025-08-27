import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import os


def load_and_save_raw(csv_path: str, save_path: str) -> pd.DataFrame:
    """Load raw CSV and save a backup to data/raw/"""
    df = pd.read_csv(csv_path)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    return df


def clean_data(df: pd.DataFrame, save_path: str) -> pd.DataFrame:
    """Drop missing values and save cleaned dataset."""
    df_cleaned = df.dropna()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df_cleaned.to_csv(save_path, index=False)
    return df_cleaned


def split_data(X, y, train_path: str, test_path: str, test_size=0.2, random_state=42):
    """Split and save train/test datasets before any scaling or resampling."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    
    os.makedirs(os.path.dirname(train_path), exist_ok=True)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    return X_train, X_test, y_train, y_test


def apply_smote(X_train, y_train):
    """Apply SMOTE to balance the training set."""
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    return X_resampled, y_resampled


def scale_and_save(X_train, X_test, y_train, y_test, save_dir: str, feature_names):
    """Scale data and save the final processed datasets."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    os.makedirs(save_dir, exist_ok=True)

    pd.DataFrame(X_train_scaled, columns=feature_names).to_csv(f"{save_dir}/X_train_scaled.csv", index=False)
    pd.DataFrame(X_test_scaled, columns=feature_names).to_csv(f"{save_dir}/X_test_scaled.csv", index=False)
    pd.DataFrame(y_train, columns=["class"]).to_csv(f"{save_dir}/y_train_resampled.csv", index=False)
    pd.DataFrame(y_test, columns=["class"]).to_csv(f"{save_dir}/y_test.csv", index=False)

    return X_train_scaled, X_test_scaled, y_train, y_test
