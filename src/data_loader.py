import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

def load_raw_data(filepath):
    """Load raw CSV data."""
    df = pd.read_csv(filepath)
    return df

def clean_data(df):
    """Drop missing values."""
    return df.dropna()

def split_data(X, y, test_size=0.2, random_state=42):
    """Split features and target into train/test sets with stratification."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)

def apply_smote(X_train, y_train, random_state=42):
    """Apply SMOTE to balance the training data."""
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    return X_resampled, y_resampled

def scale_features(X_train, X_test):
    """Scale features using StandardScaler."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler

def save_dataframe(df, filepath):
    """Save DataFrame to CSV."""
    df.to_csv(filepath, index=False)