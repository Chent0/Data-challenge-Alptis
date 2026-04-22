import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay

# =====================================================================
#Charger les données
# =====================================================================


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


df_train = charger_et_fusionner_donnees("train")
df_val = charger_et_fusionner_donnees("val")
df_eval = charger_et_fusionner_donnees("eval")

# =====================================================================
# PRÉPARATION DES FEATURES ET DE LA TARGET
# =====================================================================
target = 'target_resiliation_6mois'

# On sécurise en prenant uniquement les colonnes présentes dans les 3 bases
common_features = list(set(df_train.columns) & set(df_val.columns) & set(df_eval.columns) - {target, 'client_code'})

X_train = df_train[common_features].copy()
y_train = df_train[target]

X_val = df_val[common_features].copy()
y_val = df_val[target]

# Identification des colonnes textuelles/catégorielles
cat_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

# Traitement des dates
date_cols = [
    "client_date_debut_effet_garantie",
    "client_nps_date_reponse_n",
    "client_nps_date_reponse_n_moins1"
]
for df_temp in [X_train, X_val]:
    for col in date_cols:
        # convertir la colonne en objet datetime
        df_temp[col] = pd.to_datetime(df_temp[col], errors='coerce')
        
        #extraire le mois et l'année
        df_temp[f'{col}_annee'] = df_temp[col].dt.year
        df_temp[f'{col}_mois'] = df_temp[col].dt.month
        
        # ON SUPPRIME LA COLONNE DATETIME ORIGINALE
        df_temp.drop(columns=[col], inplace=True)


# Identification des colonnes textuelles/catégorielles

cat_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

for col in cat_cols:
    X_train[col] = X_train[col].astype('category').cat.codes
    X_val[col] = X_val[col].astype('category').cat.codes

# =====================================================================
# ENTRAÎNEMENT DU MODÈLE CATBOOST
# =====================================================================

model_cat = CatBoostClassifier(
    iterations=4000,
    learning_rate=0.1,
    depth=6,
    auto_class_weights='Balanced',
    random_state=42
)

model_cat.fit(
    X_train, y_train,
    cat_features=cat_cols,
    eval_set=(X_val, y_val),
    early_stopping_rounds=200,
    verbose=200
)

#enregistrer le modèle pour plus tard
model_cat.save_model("models/simple_catboost.cbm")
# =====================================================================
# ÉVALUATION ET VISUALISATION SUR LE JEU DE VALIDATION
# =====================================================================
y_val_prob = model_cat.predict_proba(X_val)[:, 1]
roc_auc = roc_auc_score(y_val, y_val_prob)
print(f"\n AUC CatBoost (Validation) : {roc_auc:.4f}")

# --- Courbe ROC et Matrice de Confusion ---
fpr, tpr, thresholds = roc_curve(y_val, y_val_prob)
y_val_pred = (y_val_prob > 0.5).astype(int)
cm = confusion_matrix(y_val, y_val_pred)

fig, ax = plt.subplots(1, 2, figsize=(16, 6))

# Courbe ROC
ax[0].plot(fpr, tpr, lw=2, color='darkorange', label=f'AUC = {roc_auc:.4f}')
ax[0].plot([0, 1], [0, 1], color='navy', linestyle='--')
ax[0].set_xlabel('Taux de Faux Positifs (FPR)')
ax[0].set_ylabel('Taux de Vrais Positifs (Recall)')
ax[0].set_title('Courbe ROC - CatBoost Validation')
ax[0].legend(loc="lower right")
ax[0].grid(alpha=0.3)

# Matrice de confusion
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Fidèles (0)', 'Churner (1)'])
disp.plot(ax=ax[1], cmap='Blues', values_format='d')
ax[1].set_title('Matrice de Confusion (Seuil = 0.5)')

plt.tight_layout()
plt.savefig("evaluation_modele_catboost.png", dpi=300, bbox_inches='tight')
plt.close()