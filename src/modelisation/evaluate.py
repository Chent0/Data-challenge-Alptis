"""
Model evaluation script.
Loads trained CatBoost models from disk, runs inference on the validation set,
and generates performance reports and SHAP plots.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from catboost import CatBoostClassifier
from sklearn.metrics import (
    roc_auc_score, 
    roc_curve, 
    confusion_matrix, 
    ConfusionMatrixDisplay, 
    classification_report
)

# Import the data loaders from your train script
from src.modelisation.train import load_and_merge_data, preprocess_features

FIGURES_DIR = "reports/figures"
MODELS_DIR = "saved_models"

os.makedirs(FIGURES_DIR, exist_ok=True)

# =============================================================================
# INFERENCE PIPELINE
# =============================================================================
def load_ensemble_and_predict(X_test: pd.DataFrame) -> Tuple[np.ndarray, CatBoostClassifier]:
    """Loads the 5 saved models and averages their predictions."""
    print("\n=== Loading models and generating predictions ===")
    
    test_preds = np.zeros(len(X_test))
    first_model = None
    num_models = 5

    for fold in range(1, num_models + 1):
        model_path = f"{MODELS_DIR}/catboost_fold_{fold}.cbm"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model {model_path} not found. Please run train.py first.")
        
        model = CatBoostClassifier()
        model.load_model(model_path)
        
        # Keep the first model for SHAP explainability later
        if fold == 1:
            first_model = model
            
        test_preds += model.predict_proba(X_test)[:, 1] / num_models
        print(f"Loaded model fold {fold}/5.")

    return test_preds, first_model

# =============================================================================
# PLOTTING & METRICS
# =============================================================================
def display_metrics(y_true: pd.Series, y_probs: np.ndarray, threshold: float = 0.5):
    """Prints AUC and Classification Report."""
    auc_score = roc_auc_score(y_true, y_probs)
    y_pred_binary = (y_probs > threshold).astype(int)

    print("\n" + "="*50)
    print(f"=== EVALUATION AUC SCORE : {auc_score:.4f} ===")
    print("="*50)
    print("\n=== Classification Report ===")
    print(classification_report(y_true, y_pred_binary, target_names=["Non-churn", "Churn"]))
    
    return auc_score

def generate_evaluation_plots(y_true: pd.Series, y_probs: np.ndarray, auc_score: float):
    """Saves ROC Curve and Confusion Matrix."""
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    y_pred_binary = (y_probs > 0.5).astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Ensemble Model Evaluation", fontsize=16, fontweight='bold')

    # 1. ROC Curve
    axes[0].plot(fpr, tpr, color="steelblue", lw=2, label=f"CatBoost (AUC = {auc_score:.4f})")
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    axes[0].fill_between(fpr, tpr, alpha=0.08, color="steelblue")
    axes[0].set(title="ROC Curve", xlabel="False Positive Rate", ylabel="True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    # 2. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred_binary)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-churn", "Churn"])
    disp.plot(ax=axes[1], colorbar=False, cmap="Blues")

    total = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm[i, j] / total * 100
            axes[1].text(j, i + 0.25, f"({pct:.1f}%)", ha='center', va='center',
                         fontsize=11, fontweight='bold',
                         color="white" if cm[i, j] > cm.max() / 2 else "gray")

    axes[1].set(title="Confusion Matrix")
    
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/model_results.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIGURES_DIR}/model_results.png")

def generate_shap_plot(model: CatBoostClassifier, X_test: pd.DataFrame):
    """Computes SHAP values and saves the summary plot."""
    print("\nCalculating SHAP values (this may take a minute)...")
    
    # SHAP fails on raw datetime objects, enforce dropping if any remain
    datetime_cols = X_test.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    X_test_shap = X_test.drop(columns=datetime_cols) if datetime_cols else X_test

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test_shap)

    shap.summary_plot(shap_values, X_test_shap, show=False)
    plt.savefig(f"{FIGURES_DIR}/shap_summary_plot.png", bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Saved: {FIGURES_DIR}/shap_summary_plot.png")

# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    # 1. Load Train and Target Validation data (change "val" to "eval" if testing final submission)
    df_train = load_and_merge_data("train")
    df_val = load_and_merge_data("val") 

    # 2. Apply preprocessing
    _, _, X_val, y_val, _ = preprocess_features(df_train, df_val)

    # 3. Inference
    val_preds, sample_model = load_ensemble_and_predict(X_val)

    # 4. Results & Plots
    auc_score = display_metrics(y_val, val_preds)
    generate_evaluation_plots(y_val, val_preds, auc_score)
    generate_shap_plot(sample_model, X_val)

if __name__ == "__main__":
    main()