# Documentation : prétraitement des données sur les impayés
 
**Fichier source :** `apprentissage_impayes_2023_11.ipynb`  
**Fichier de sortie :** `apprentissage_impayes_traitee_mathis.csv`

---

## 1. Contexte 
La base brute `data_impaye` est une base **transactionnelle** (plusieurs lignes par client). L'objectif de ce module est de nettoyer ces données et de les agréger pour fournir **une ligne unique par client**, enrichie d'indicateurs de risque (gravité, récence, montant) utilisables pour la prédiction du churn.

## 2. Données en entrée
*   **Source :** `apprentissage_impayes_2023_11.csv`
*   **Volumétrie :** ~15 500 incidents.
*   **Clé de jointure :** `client_code`.
*   **Particularité :** les dates de fin d'action manquantes (`NaN`) signifient que le dossier est toujours en cours.

## 3. Méthodologie de Traitement

### A. Nettoyage
*   Conversion des colonnes dates (`impaye_date_debut_action`, `impaye_date_fin_action`) au format `datetime`.
*   Création d'un flag binaire pour les dossiers actifs (non clos).

### B. Feature Engineering (Score de Gravité)
Une échelle de sévérité (1 à 7) a été appliquée sur la colonne `impaye_type_action` :
*   **Faible (1-3) :** 1er/2ème impayé, lettre de relance.
*   **Moyen (4) :** mise en demeure.
*   **Critique (5-7) :** suspension de garanties, contentieux, recouvrement.

### C. Agrégation
Les données ont été regroupées par `client_code` pour extraire des statistiques résumées.

---

## 4. Dictionnaire des Variables (Output)

Le fichier CSV généré contient les colonnes suivantes :

| Variable | Type | Description |
| :--- | :--- | :--- |
| `client_code` | ID | Identifiant unique du client. |
| `nb_impayes` | Int | Nombre total d'incidents de paiement dans l'historique. |
| `montant_total_impayes` | Float | Somme cumulée des montants impayés (€). |
| `montant_moyen_impayes` | Float | Montant moyen par incident (€). |
| `montant_max_impayes` | Float | Le montant le plus élevé jamais impayé par ce client. |
| `gravite_max_impaye` | Int (1-7) | Le niveau de gravité maximal atteint (ex: 6 = a déjà eu du contentieux). |
| `est_en_impaye_actuellement` | Binary | `1` si le client a un dossier ouvert (date fin manquante), `0` sinon. |
| `jours_depuis_dernier_impaye` | Int | Nombre de jours écoulés entre le dernier incident et la date de référence (01/12/2023). |

---

## 5. Instructions pour la fusion (merge)

Lors de la jointure avec la table principale (`Portefeuille`) :
1.  Effectuer un **LEFT JOIN** sur `client_code`.
2.  Les clients présents dans le portefeuille mais absents de ce fichier sont des "bons payeurs".
3.  **Il faut remplir les valeurs nulles (`NaN`) générées par la jointure ainsi :**

```python
# Exemple de code pour le merge
df_final = df_portefeuille.merge(df_impayes, on='client_code', how='left')

values_to_fill = {
    'nb_impayes': 0,
    'montant_total_impayes': 0.0,
    'montant_moyen_impayes': 0.0,
    'montant_max_impayes': 0.0,
    'gravite_max_impaye': 0,       # 0 = Aucun historique
    'est_en_impaye_actuellement': 0,
    'jours_depuis_dernier_impaye': 9999 # Valeur arbitraire "Jamais"
}

df_final.fillna(values_to_fill, inplace=True)
```