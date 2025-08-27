import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from src.preprocessing import (
    load_and_save_raw, clean_data, split_data, apply_smote, scale_and_save
)
from src.model import get_models, train_and_evaluate_models, plot_roc_curves
from src.evaluation import plot_confusion_matrix, plot_precision_recall_curve, plot_roc_curve

# Paths
raw_path = 'data/raw/original_dataset.csv'
cleaned_path = 'data/processed/cleaned_dataset.csv'
train_path = 'data/processed/train.csv'
test_path = 'data/processed/test.csv'
processed_dir = 'data/processed'

# --- Data Loading & Preprocessing ---
df = load_and_save_raw('your/source/path/1year.csv', raw_path)
df_clean = clean_data(df, cleaned_path)
X = df_clean.drop('class', axis=1)
y = df_clean['class']
X_train, X_test, y_train, y_test = split_data(X, y, train_path, test_path)
X_train_resampled, y_train_resampled = apply_smote(X_train, y_train)
X_train_scaled, X_test_scaled, y_train_final, y_test_final = scale_and_save(
    X_train_resampled, X_test, y_train_resampled, y_test, processed_dir, X.columns
)

# --- Model Training & Evaluation ---
results = train_and_evaluate_models(X_train_scaled, y_train_final, X_test_scaled, y_test_final)
df_results = pd.DataFrame(results).set_index("Model").sort_values("F1 Score", ascending=False)
print(df_results)

models = get_models()
for model in models.values():
    model.fit(X_train_scaled, y_train_final)

# Plot ROC curves for all models
plot_roc_curves(models, X_test_scaled, y_test_final)

# Best model based on F1 Score
best_model_name = df_results.index[0]
print(f"Best model by F1 score: {best_model_name}")
best_model = models[best_model_name]

# Predictions with best model
y_pred_best = best_model.predict(X_test_scaled)

# Confusion matrix visualization
ConfusionMatrixDisplay.from_predictions(
    y_test_final, y_pred_best, display_labels=["Non-Bankrupt", "Bankrupt"]
)
plt.title(f"Confusion Matrix: {best_model_name}")
plt.show()

# Classification report
print(classification_report(y_test_final, y_pred_best))

# Additional plots
plot_confusion_matrix(best_model, X_test_scaled, y_test_final, class_names=["Non-Bankrupt", "Bankrupt"])
plot_precision_recall_curve(best_model, X_test_scaled, y_test_final)
plot_roc_curve(best_model, X_test_scaled, y_test_final)
