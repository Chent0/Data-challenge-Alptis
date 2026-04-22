import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
import shap
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, classification_report
import numpy as np
from catboost import CatBoostClassifier

def charger_et_fusionner_donnees(split_name, path_base="s3://projet-bdc-alptis-g1/data/processed/"):
    """
    Charge les 5 tables d'un split donné (train, val ou eval) et les fusionne.
    """
    print(f"Chargement des données : {split_name.upper()}...")
    
    # Chargement dynamique
    df_portefeuille = pd.read_csv(f"{path_base}{split_name}_portefeuille_traitees.csv", sep=";", engine="python")
    df_consommations = pd.read_csv(f"{path_base}{split_name}_consommations_traitees.csv", sep=";", engine="python")
    df_reclamations = pd.read_csv(f"{path_base}{split_name}_reclamations_traitees.csv", sep=";", engine="python")
    df_impayes = pd.read_csv(f"{path_base}{split_name}_impayes_traitees.csv", sep=";", engine="python")
    df_interactions = pd.read_csv(f"{path_base}{split_name}_interactions_traitees.csv", sep=";", engine="python")

    # Jointure
    df_merged = df_portefeuille.merge(df_consommations, on='client_code', how='left') \
                               .merge(df_reclamations, on='client_code', how='left') \
                               .merge(df_impayes, on='client_code', how='left') \
                               .merge(df_interactions, on='client_code', how='left')
    
    return df_merged

if __name__ == "__main__" :

    df_train = charger_et_fusionner_donnees("train")
    df_val = charger_et_fusionner_donnees("val")
    df_eval = charger_et_fusionner_donnees("eval")

    # DÉFINITION DES FEATURES
    target = 'target_resiliation_6mois'
    common_features = list(set(df_train.columns) & set(df_val.columns) & set(df_eval.columns) - {target})
    features_finales = [f for f in common_features if f not in ['client_code']]

    X_train = df_train[features_finales].copy()
    y_train = df_train[target]
    X_val = df_val[features_finales].copy()
    y_val = df_val[target]

    # SUPPRESSION DES DATES BRUTES (Pour éviter le crash "NaT")
    date_cols = [
        "client_date_debut_effet_garantie",
        "client_nps_date_reponse_n",
        "client_nps_date_reponse_n_moins1"
    ]

    for col in date_cols:
        if col in X_train.columns:
            X_train = X_train.drop(columns=[col])
        if col in X_val.columns:
            X_val = X_val.drop(columns=[col])

    # Sécurité : on supprime toute colonne datetime résiduelle
    datetime_cols = X_train.select_dtypes(include=['datetime', 'datetimetz']).columns.tolist()
    if datetime_cols:
        X_train = X_train.drop(columns=datetime_cols)
        X_val = X_val.drop(columns=datetime_cols)

    # SÉCURISATION DES CATÉGORIES (Pour éviter le crash "NoneType")
    cat_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

    for col in cat_cols:
        # On remplit les vides d'ABORD, puis on convertit en texte pur
        X_train[col] = X_train[col].fillna('Manquant').astype(str)
        X_val[col] = X_val[col].fillna('Manquant').astype(str)

    print("Dates supprimées avec succès.")
    print(f"Nombre de variables catégorielles détectées et sécurisées : {len(cat_cols)}")



    # Paramètres optimisés
    params = {
        "iterations": 2000, 
        "learning_rate": 0.05,
        "depth": 6,
        "auto_class_weights": "Balanced",
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "random_seed": 42,
        "verbose": 0
    }

    # Initialisation de la validation croisée stratifiée
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_preds = np.zeros(len(X_train)) # Pour l'évaluation sur le Train
    val_preds = np.zeros(len(X_val))   # Pour l'évaluation sur la Validation
    models = []                        # On va stocker nos 5 modèles

    print("=== Lancement de la Cross-Validation Stratifiée CatBoost (Ensembling OOF) ===\n")

    for fold, (train_idx, valid_idx) in enumerate(skf.split(X_train, y_train)):
        X_fold_train, y_fold_train = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_fold_valid, y_fold_valid = X_train.iloc[valid_idx], y_train.iloc[valid_idx]
        
        # Entraînement avec Early Stopping
        model = CatBoostClassifier(**params)
        model.fit(
            X_fold_train, y_fold_train,
            eval_set=(X_fold_valid, y_fold_valid),
            cat_features=cat_cols,
            early_stopping_rounds=100,
            verbose=200
        )
        
        # Stockage des prédictions
        oof_preds[valid_idx] = model.predict_proba(X_fold_valid)[:, 1]
        val_preds += model.predict_proba(X_val)[:, 1] / skf.n_splits # Moyenne de l'ensemble
        models.append(model)
        
        best_iter = model.get_best_iteration()
        fold_auc = model.get_best_score()['validation']['AUC']
        print(f"Fold {fold+1} terminé | Meilleure itération: {best_iter} | AUC: {fold_auc:.4f}")

    # Évaluation globale
    oof_auc = roc_auc_score(y_train, oof_preds)
    val_auc = roc_auc_score(y_val, val_preds)

    print("\n" + "="*60)
    print(f"=== OOF AUC (Performances réelles sur l'historique) : {oof_auc:.4f}")
    print(f"=== AUC Validation (Ensemble des 5 modèles)         : {val_auc:.4f}")
    print("="*60)

    # Variables pour les graphes suivants
    y_val_proba = val_preds
    y_pred = (val_preds > 0.5).astype(int)

    print("\n=== Classification Report (Ensemble sur Set de Validation) ===")
    print(classification_report(y_val, y_pred, target_names=["Non-résiliant", "Résiliant"]))

    fpr, tpr, thresholds = roc_curve(y_val, y_val_proba)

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
    cm = confusion_matrix(y_val, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-churn", "Churn"])
    disp.plot(ax=axes[1], colorbar=False, cmap="Blues")

    total = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm[i, j] / total * 100
            axes[1].text(j, i + 0.25, f"({pct:.1f}%)",
                        ha='center', va='center',
                        fontsize=11, fontweight='bold',
                        color="white" if cm[i, j] > cm.max() / 2 else "gray")

    axes[1].set_title("Confusion Matrix", fontsize=14)
    axes[1].set_xlabel("Predicted Label", fontsize=12)
    axes[1].set_ylabel("True Label", fontsize=12)

    plt.tight_layout()
    plt.savefig("reports/figures/model_results.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Shap values
    

    # Exclure les dates car SHAP n'aime pas les objets datetime bruts
    datetime_cols = X_train.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    X_train_shap = X_train.drop(columns=datetime_cols) if datetime_cols else X_train
    X_val_shap = X_val.drop(columns=datetime_cols) if datetime_cols else X_val

    print("Calcul des valeurs SHAP basé sur un seul modèle")
    # On utilise un des modèles de l'ensemble pour l'explicabilité 
    model_shap = models[0] 

    explainer = shap.TreeExplainer(model_shap)
    shap_values = explainer(X_val_shap)

    shap.summary_plot(shap_values, X_val_shap)
    plt.savefig("reports/figures/shap_summary_plot.png", bbox_inches='tight', dpi=300)
    plt.close()