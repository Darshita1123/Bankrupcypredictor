import os
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, ConfusionMatrixDisplay
from sklearn.metrics import precision_recall_curve, average_precision_score
def plot_roc_curves(models, X_test, y_test):
    fig_dir = '../report/figures'
    os.makedirs(fig_dir, exist_ok=True)

    plt.figure(figsize=(10, 7))
    
    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            plt.plot(fpr, tpr, label=f"{name}")

    plt.plot([0, 1], [0, 1], 'k--', label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()

    # Save figure before showing
    fig_path = os.path.join(fig_dir, 'roc_curves.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved at {fig_path}")
    plt.show()


def plot_confusion_matrix(y_test, y_pred, model_name):
    fig_dir = '../report/figures'
    os.makedirs(fig_dir, exist_ok=True)

    disp = ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["Non-Bankrupt", "Bankrupt"]
    )
    disp.ax_.set_title(f"Confusion Matrix: {model_name}")

    fig_path = os.path.join(fig_dir, f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved at: {fig_path}")
    plt.show()

def plot_precision_recall_curves(models, X_test, y_test):
    fig_dir = '../report/figures'
    os.makedirs(fig_dir, exist_ok=True)

    plt.figure(figsize=(10, 7))

    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            y_scores = model.predict_proba(X_test)[:, 1]
            precision, recall, _ = precision_recall_curve(y_test, y_scores)
            avg_precision = average_precision_score(y_test, y_scores)
            plt.plot(recall, precision, label=f"{name} (AP={avg_precision:.2f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.legend()

    # Save figure before show
    fig_path = os.path.join(fig_dir, 'precision_recall_curves.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"Precision-Recall curve saved at: {fig_path}")
    plt.show()