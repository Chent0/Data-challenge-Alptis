"""
Model training pipeline for Churn Prediction.
Trains a CatBoost Classifier using Stratified K-Fold cross-validation
and saves the models to disk for later evaluation.
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Any
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

# =============================================================================
# CONSTANTS & CONFIGURATION
# =============================================================================
BASE_S3_PATH = "s3://projet-bdc-alptis-g1/data/processed/"
TARGET_COL = "target_resiliation_6mois"
MODELS_DIR = "saved_models"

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

os.makedirs(MODELS_DIR, exist_ok=True)

# =============================================================================
# DATA UTILITIES (Can be imported by evaluate.py)
# =============================================================================
def load_and_merge_data(split_name: str, base_path: str = BASE_S3_PATH) -> pd.DataFrame:
    """Loads and merges the 5 processed feature datasets for a given split."""
    print(f"Loading data for split: {split_name.upper()}...")
    df_portfolio = pd.read_csv(f"{base_path}{split_name}_portefeuille_traitees.csv", sep=";", engine="python")
    df_usage = pd.read_csv(f"{base_path}{split_name}_consommations_traitees.csv", sep=";", engine="python")
    df_complaints = pd.read_csv(f"{base_path}{split_name}_reclamations_traitees.csv", sep=";", engine="python")
    df_unpaid = pd.read_csv(f"{base_path}{split_name}_impayes_traitees.csv", sep=";", engine="python")
    df_interactions = pd.read_csv(f"{base_path}{split_name}_interactions_traitees.csv", sep=";", engine="python")

    return (
        df_portfolio.merge(df_usage, on='client_code', how='left')
                    .merge(df_complaints, on='client_code', how='left')
                    .merge(df_unpaid, on='client_code', how='left')
                    .merge(df_interactions, on='client_code', how='left')
    )

def preprocess_features(df_train: pd.DataFrame, df_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, List[str]]:
    """Cleans features, removes dates, and secures categorical variables."""
    common_features = list(set(df_train.columns) & set(df_test.columns) - {TARGET_COL})
    final_features = [f for f in common_features if f != 'client_code']

    X_train, y_train = df_train[final_features].copy(), df_train[TARGET_COL]
    X_test, y_test = df_test[final_features].copy(), df_test[TARGET_COL]

    # Drop date columns
    existing_dates = [col for col in DATE_COLS_TO_DROP if col in X_train.columns]
    X_train = X_train.drop(columns=existing_dates, errors="ignore")
    X_test = X_test.drop(columns=existing_dates, errors="ignore")

    datetime_cols = X_train.select_dtypes(include=['datetime', 'datetimetz']).columns.tolist()
    if datetime_cols:
        X_train = X_train.drop(columns=datetime_cols)
        X_test = X_test.drop(columns=datetime_cols)

    # Secure categoricals
    cat_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    for col in cat_cols:
        X_train[col] = X_train[col].fillna('Missing').astype(str)
        X_test[col] = X_test[col].fillna('Missing').astype(str)
        
    return X_train, y_train, X_test, y_test, cat_cols

# =============================================================================
# MODELING
# =============================================================================
def train_and_save_ensemble(X_train: pd.DataFrame, y_train: pd.Series, cat_cols: List[str]):
    """Trains an ensemble of CatBoost models and saves them to disk."""
    print(f"\n=== Starting 5-Fold Training ===")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(X_train))

    for fold, (train_idx, valid_idx) in enumerate(skf.split(X_train, y_train)):
        X_fold_train, y_fold_train = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_fold_valid, y_fold_valid = X_train.iloc[valid_idx], y_train.iloc[valid_idx]
        
        model = CatBoostClassifier(**CATBOOST_PARAMS)
        model.fit(
            X_fold_train, y_fold_train,
            eval_set=(X_fold_valid, y_fold_valid),
            cat_features=cat_cols,
            early_stopping_rounds=100,
            verbose=200
        )
        
        oof_preds[valid_idx] = model.predict_proba(X_fold_valid)[:, 1]
        
        # Save the model
        model_path = f"{MODELS_DIR}/catboost_fold_{fold + 1}.cbm"
        model.save_model(model_path)
        print(f"Fold {fold + 1} saved to {model_path} (AUC: {model.get_best_score()['validation']['AUC']:.4f})\n")

    print(f"=== OOF Train AUC: {roc_auc_score(y_train, oof_preds):.4f} ===")

def main():
    df_train = load_and_merge_data("train")
    df_val = load_and_merge_data("val") # We use Val here just to fit the preprocessor format
    
    X_train, y_train, _, _, cat_cols = preprocess_features(df_train, df_val)
    train_and_save_ensemble(X_train, y_train, cat_cols)
    print("Training complete. Models are ready for evaluation.")

if __name__ == "__main__":
    main()