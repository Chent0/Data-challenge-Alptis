"""
Model training pipeline for Churn Prediction.
Trains a CatBoost Classifier using Stratified K-Fold cross-validation
and generates evaluation metrics and explainability (SHAP) plots.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from typing import Tuple, List, Dict, Any
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, 
    roc_curve, 
    confusion_matrix, 
    ConfusionMatrixDisplay, 
    classification_report
)

# =============================================================================
# CONSTANTS & CONFIGURATION
# =============================================================================
BASE_S3_PATH = "s3://projet-bdc-alptis-g1/data/processed/"
TARGET_COL = "target_resiliation_6mois"
FIGURES_DIR = "reports/figures"

DATE_COLS_TO_DROP = [
    "client_date_debut_effet_garantie",
    "client_nps_date_reponse_n",
    "client_nps_date_reponse_n_moins1"
]

CATBOOST_PARAMS = {
    "iterations": 2000, 
    "learning_rate": 0.05,
    "depth": 6,
    "auto_class_weights": "Balanced",
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "random_seed": 42,
    "verbose": 0
}

# Ensure output directory exists
os.makedirs(FIGURES_DIR, exist_ok=True)


# =============================================================================
# DATA LOADING & PREPROCESSING
# =============================================================================
def load_and_merge_data(split_name: str, base_path: str = BASE_S3_PATH) -> pd.DataFrame:
    """
    Loads and merges the 5 processed feature datasets for a given split.
    """
    print(f"Loading data for split: {split_name.upper()}...")
    
    # Load files dynamically
    df_portfolio = pd.read_csv(f"{base_path}{split_name}_portefeuille_traitees.csv", sep=";", engine="python")
    df_usage = pd.read_csv(f"{base_path}{split_name}_consommations_traitees.csv", sep=";", engine="python")
    df_complaints = pd.read_csv(f"{base_path}{split_name}_reclamations_traitees.csv", sep=";", engine="python")
    df_unpaid = pd.read_csv(f"{base_path}{split_name}_impayes_traitees.csv", sep=";", engine="python")
    df_interactions = pd.read_csv(f"{base_path}{split_name}_interactions_traitees.csv", sep=";", engine="python")

    # Left join all datasets on client_code
    df_merged = (
        df_portfolio.merge(df_usage, on='client_code', how='left')
                    .merge(df_complaints, on='client_code', how='left')
                    .merge(df_unpaid, on='client_code', how='left')
                    .merge(df_interactions, on='client_code', how='left')
    )
    
    return df_merged


def preprocess_features(df_train: pd.DataFrame, df_val: pd.DataFrame, df_eval: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, List[str]]:
    """
    Cleans and aligns features across datasets, removes datetime columns, 
    and handles missing values in categorical columns.
    """
    # 1. Identify common features to ensure alignment across all sets
    common_features = list(set(df_train.columns) & set(df_val.columns) & set(df_eval.columns) - {TARGET_COL})
    final_features = [f for f in common_features if f != 'client_code']

    X_train = df_train[final_features].copy()
    y_train = df_train[TARGET_COL]
    
    X_val = df_val[final_features].copy()
    y_val = df_val[TARGET_COL]

    # 2. Drop raw date columns to prevent model crashes
    existing_dates_to_drop = [col for col in DATE_COLS_TO_DROP if col in X_train.columns]
    X_train = X_train.drop(columns=existing_dates_to_drop, errors="ignore")
    X_val = X_val.drop(columns=existing_dates_to_drop, errors="ignore")

    # Fallback: remove any lingering datetime variables
    datetime_cols = X_train.select_dtypes(include=['datetime', 'datetimetz']).columns.tolist()
    if datetime_cols:
        X_train = X_train.drop(columns=datetime_cols)
        X_val = X_val.drop(columns=datetime_cols)

    # 3. Secure categorical columns (fill NaNs and convert to string)
    cat_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    
    for col in cat_cols:
        X_train[col] = X_train[col].fillna('Missing').astype(str)
        X_val[col] = X_val[col].fillna('Missing').astype(str)

    print("Datetime columns successfully removed.")
    print(f"Number of categorical variables detected and processed: {len(cat_cols)}")
    
    return X_train, y_train, X_val, y_val, cat_cols


# =============================================================================
# MODELING
# =============================================================================
def train_catboost_ensemble(
    X_train: pd.DataFrame, 
    y_train: pd.Series, 
    X_val: pd.DataFrame, 
    y_val: pd.Series, 
    cat_cols: List[str],
    params: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray, List[CatBoostClassifier]]:
    """
    Trains an ensemble of CatBoost models using Stratified K-Fold CV.
    Returns Out-Of-Fold (OOF) predictions, validation predictions, and the trained models.
    """
    print("\n=== Starting Stratified CatBoost Cross-Validation (Ensembling OOF) ===\n")
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    oof_preds = np.zeros(len(X_train))
    val_preds = np.zeros(len(X_val))
    models = []

    for fold, (train_idx, valid_idx) in enumerate(skf.split(X_train, y_train)):
        X_fold_train, y_fold_train = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_fold_valid, y_fold_valid = X_train.iloc[valid_idx], y_train.iloc[valid_idx]
        
        model = CatBoostClassifier(**params)
        model.fit(
            X_fold_train, y_fold_train,
            eval_set=(X_fold_valid, y_fold_valid),
            cat_features=cat_cols,
            early_stopping_rounds=100,
            verbose=200
        )
        
        # Store validation predictions for the current fold
        oof_preds[valid_idx] = model.predict_proba(X_fold_valid)[:, 1]
        
        # Accumulate predictions on the holdout validation set
        val_preds += model.predict_proba(X_val)[:, 1] / skf.n_splits
        models.append(model)
        
        best_iter = model.get_best_iteration()
        fold_auc = model.get_best_score()['validation']['AUC']
        print(f"Fold {fold + 1} complete | Best Iteration: {best_iter} | AUC: {fold_auc:.4f}\n")

    return oof_preds, val_preds, models


# =============================================================================
# EVALUATION & PLOTTING
# =============================================================================
def evaluate_performance(y_train: pd.Series, oof_preds: np.ndarray, y_val: pd.Series, val_preds: np.ndarray):
    """
    Calculates and prints performance metrics (AUC, Classification Report).
    """
    oof_auc = roc_auc_score(y_train, oof_preds)
    val_auc = roc_auc_score(y_val, val_preds)

    print("\n" + "="*60)
    print(f"=== OOF AUC (Internal Train Performance)      : {oof_auc:.4f}")
    print(f"=== Validation AUC (5-Model Ensemble Average) : {val_auc:.4f}")
    print("="*60)

    y_pred_binary = (val_preds > 0.5).astype(int)
    print("\n=== Validation Set Classification Report ===")
    print(classification_report(y_val, y_pred_binary, target_names=["Non-churn", "Churn"]))


def plot_metrics(y_val: pd.Series, val_preds: np.ndarray):
    """
    Plots and saves the ROC Curve and Confusion Matrix.
    """
    val_auc = roc_auc_score(y_val, val_preds)
    fpr, tpr, _ = roc_curve(y_val, val_preds)
    y_pred_binary = (val_preds > 0.5).astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Overall Model Evaluation (5-Fold Ensemble)", fontsize=16, fontweight='bold')

    # ROC CURVE
    axes[0].plot(fpr, tpr, color="steelblue", lw=2, label=f"CatBoost Ensemble (AUC = {val_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1, label="Random Model")
    axes[0].fill_between(fpr, tpr, alpha=0.08, color="steelblue")
    axes[0].set_title("ROC Curve", fontsize=14)
    axes[0].set_xlabel("False Positive Rate (FPR)", fontsize=12)
    axes[0].set_ylabel("True Positive Rate (TPR)", fontsize=12)
    axes[0].legend(loc="lower right", fontsize=11)
    axes[0].set_xlim([0, 1])
    axes[0].set_ylim([0, 1.02])
    axes[0].grid(alpha=0.3)

    # CONFUSION MATRIX
    cm = confusion_matrix(y_val, y_pred_binary)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-churn", "Churn"])
    disp.plot(ax=axes[1], colorbar=False, cmap="Blues")

    total = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm[i, j] / total * 100
            # Adding percentage text above the standard integer display
            axes[1].text(j, i + 0.25, f"({pct:.1f}%)",
                         ha='center', va='center',
                         fontsize=11, fontweight='bold',
                         color="white" if cm[i, j] > cm.max() / 2 else "gray")

    axes[1].set_title("Confusion Matrix", fontsize=14)
    axes[1].set_xlabel("Predicted Label", fontsize=12)
    axes[1].set_ylabel("True Label", fontsize=12)

    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/model_results.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved evaluation plots to reports/figures/model_results.png")


def generate_shap_plot(model: CatBoostClassifier, X_val: pd.DataFrame):
    """
    Computes SHAP values using the provided model and saves a summary plot.
    """
    print("\nCalculating SHAP values based on the first ensemble model...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_val)

    shap.summary_plot(shap_values, X_val, show=False)
    plt.savefig(f"{FIGURES_DIR}/shap_summary_plot.png", bbox_inches='tight', dpi=300)
    plt.close()
    print("Saved SHAP summary plot to reports/figures/shap_summary_plot.png")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    # 1. Load Data
    df_train = load_and_merge_data("train")
    df_val = load_and_merge_data("val")
    df_eval = load_and_merge_data("eval")

    # 2. Preprocess Data
    X_train, y_train, X_val, y_val, cat_cols = preprocess_features(df_train, df_val, df_eval)

    # 3. Train Ensemble
    oof_preds, val_preds, models = train_catboost_ensemble(
        X_train, y_train, X_val, y_val, cat_cols, CATBOOST_PARAMS
    )

    # 4. Evaluate & Plot Results
    evaluate_performance(y_train, oof_preds, y_val, val_preds)
    plot_metrics(y_val, val_preds)

    # 5. Explainability (SHAP)
    # Exclude any remaining raw dates just in case (SHAP is strict with object/datetimes)
    datetime_cols = X_val.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    X_val_shap = X_val.drop(columns=datetime_cols) if datetime_cols else X_val
    
    generate_shap_plot(models[0], X_val_shap)

if __name__ == "__main__":
    main()