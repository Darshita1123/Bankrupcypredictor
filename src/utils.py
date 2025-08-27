import os
import json
import random
import numpy as np

def create_dir_if_not_exists(dir_path: str):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

def save_json(obj, filepath):
    with open(filepath, 'w') as f:
        json.dump(obj, f, indent=4)

def load_json(filepath):
    with open(filepath, 'r') as f:
        return json.load(f)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    # torch.manual_seed(seed)  # if using pytorch
    # torch.cuda.manual_seed_all(seed)

def clean_column_names(df):
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    return df