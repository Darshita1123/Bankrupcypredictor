import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    precision_recall_curve,
    average_precision_score,
    roc_curve,
    auc
)

def plot_confusion_matrix(model, X_test, y_test, class_names=None):
    y_pred = model.predict(X_test)
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=class_names)
    plt.title(f"Confusion Matrix: {model.__class__.__name__}")
    plt.show()
    print(f"Classification Report for {model.__class__.__name__}:\n")
    print(classification_report(y_test, y_pred))

def plot_precision_recall_curve(model, X_test, y_test):
    if hasattr(model, "predict_proba"):
        y_scores = model.predict_proba(X_test)[:, 1]
    else:
        print(f"Model {model.__class__.__name__} does not support predict_proba.")
        return
    
    precision, recall, _ = precision_recall_curve(y_test, y_scores)
    avg_precision = average_precision_score(y_test, y_scores)

    plt.figure(figsize=(8,6))
    plt.plot(recall, precision, label=f'AP = {avg_precision:.2f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve: {model.__class__.__name__}')
    plt.legend()
    plt.show()

def plot_roc_curve(model, X_test, y_test):
    if hasattr(model, "predict_proba"):
        y_scores = model.predict_proba(X_test)[:, 1]
    else:
        print(f"Model {model.__class__.__name__} does not support predict_proba.")
        return

    fpr, tpr, _ = roc_curve(y_test, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8,6))
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve: {model.__class__.__name__}')
    plt.legend()
    plt.show()

def print_classification_metrics(y_true, y_pred):
    print(classification_report(y_true, y_pred))