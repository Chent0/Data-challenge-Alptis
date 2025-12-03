# Documentation : prétraitement des données sur les réclamations

**Fichier source :** `pretraitement_reclamations_mathis.ipynb`  
**Fichier de sortie :** `apprentissage_reclamations_traitee_mathis.csv`

---

## 1. Contexte
La base brute `data_reclamation` est une base **transactionnelle** (interactions client/service client). L'objectif de ce module est de structurer ces échanges pour fournir **une ligne unique par client**, enrichie d'indicateurs de satisfaction (réponses négatives), de sévérité et de délais de traitement pour anticiper la résiliation.

## 2. Données en entrée
*   **Source :** `apprentissage_reclamations_2023_11.csv`
*   **Volumétrie :** ~11 000 réclamations.
*   **Clé de jointure :** `client_code`.
*   **Particularité :** la variable `recla_solution_trouvee` permet de distinguer les issues positives des refus, et les dates manquantes indiquent des dossiers en cours.

## 3. Méthodologie de Traitement

### A. Nettoyage
*   Conversion des dates (`recla_date_reception`, `recla_date_cloture`) et calcul de la durée de traitement (en jours).
*   Pour les dossiers non clos, la durée est calculée jusqu'à la date d'extraction des données.

### B. Feature Engineering (Score de Frustration)
Plusieurs indicateurs ont été créés pour qualifier l'intensité du mécontentement :
*   **Gravité (1-5) :** basée sur le motif (gestion < souscription < prime < sinistre < résiliation).
*   **Sensibilité :** bonus de gravité (+2) si le dossier est marqué sensible ou provient d'un courrier formel.
*   **Issue :** identification binaire des réponses jugées "négatives" par l'assureur.

### C. Agrégation
Les données ont été regroupées par `client_code` en comptant spécifiquement les événements critiques (nombre de refus, nombre de menaces de résiliation).

---

## 4. Dictionnaire des Variables (Output)

Le fichier CSV généré contient les colonnes suivantes :

| Variable | Type | Description |
| :--- | :--- | :--- |
| `client_code` | ID | Identifiant unique du client. |
| `nb_reclamations` | Int | Nombre total de réclamations effectuées. |
| `nb_reponses_negatives` | Int | Nombre de dossiers s'étant soldés par un refus ou une réponse négative. |
| `nb_sinistres` | Int | Nombre de réclamations portant spécifiquement sur des sinistres. |
| `nb_resili_demandes` | Int | Nombre de réclamations concernant une demande de résiliation. |
| `nb_en_cours` | Int | Nombre de dossiers actuellement ouverts (non résolus). |
| `duree_traitement_moy` | Float | Temps d'attente moyen pour ce client (jours). |
| `gravite_max` | Int (1-7) | Le score de complexité maximal atteint lors d'un échange. |
| `jours_depuis_derniere_recla` | Int | Nombre de jours écoulés depuis la dernière interaction SAV. |

---

## 5. Instructions pour la fusion (merge)

Lors de la jointure avec la table principale (`Portefeuille`) :
1.  Effectuer un **LEFT JOIN** sur `client_code`.
2.  Les clients absents de ce fichier sont considérés comme n'ayant jamais fait de réclamation (clients silencieux).
3.  **Il faut remplir les valeurs nulles (`NaN`) générées par la jointure ainsi :**

```python
# Exemple de code pour le merge
df_final = df_portefeuille.merge(df_reclamations, on='client_code', how='left')

values_to_fill = {
    'nb_reclamations': 0,
    'nb_reponses_negatives': 0,
    'nb_sinistres': 0,
    'nb_resili_demandes': 0,
    'nb_en_cours': 0,
    'duree_traitement_moy': 0.0,
    'gravite_max': 0,              # 0 = Aucun historique litigieux
    'jours_depuis_derniere_recla': 9999 # Valeur arbitraire "Jamais"
}

df_final.fillna(values_to_fill, inplace=True)
```