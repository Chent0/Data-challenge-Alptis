import pandas as pd
import numpy as np
import s3fs
import os

S3_ENDPOINT_URL = "https://" + os.environ["AWS_S3_ENDPOINT"]
fs = s3fs.S3FileSystem(client_kwargs={'endpoint_url': S3_ENDPOINT_URL})
#chargement des données
BUCKET_train = "s3://projet-bdc-data/alptis/training"
BUCKET_val   = "s3://projet-bdc-data/alptis/validation"
BUCKET_eval  = "s3://projet-bdc-data/alptis/evaluation"


#Configuration des chemins et des suffixes
config_sets = {
    'train': {
        'bucket': BUCKET_train, 
        'prefix': 'apprentissage', 
        'date': '2023_11'
    },
    'val': {
        'bucket': BUCKET_val,   
        'prefix': 'validation',    
        'date': '2024_11'
    },
    'eval': {
        'bucket': BUCKET_eval,  
        'prefix': 'evaluation',    
        'date': '2024_11'
    }
}

categories = ['consommations', 'impayes', 'reclamations', 'portefeuille']
datasets = {}

print("Début du chargement des fichiers...")

for set_name, conf in config_sets.items():
    datasets[set_name] = {} 
    
    for cat in categories:
        file_name = f"{conf['prefix']}_{cat}_{conf['date']}.csv"
        full_path = f"{conf['bucket']}/{file_name}"
        
        try:
            print(f"Chargement de {set_name} - {cat} ...")
            
            # Utilisation de votre objet fs existant
            with fs.open(full_path, mode="rb") as file_in:
                # On charge le CSV
                datasets[set_name][cat] = pd.read_csv(file_in, sep=";")
                
        except FileNotFoundError:
            print(f"ATTENTION : Le fichier {full_path} n'existe pas.")
        except Exception as e:
            print(f"Erreur lors du chargement de {full_path} : {e}")

print("\n--- Chargement terminé ! ---")

###### IMPAYES ##########
def generer_features_impayes(df_input, date_ref_str):
    """
    Agrège les données d'impayés par client à une date de référence donnée.
    
    Arguments:
    - df_input : DataFrame brut des impayés/contentieux
    - date_ref_str : Date de référence pour l'analyse (ex: '2023-12-01')
    
    Retourne:
    - df_agg : DataFrame avec une ligne par client et les indicateurs calculés
    """
    
    df = df_input.copy()
    date_reference = pd.to_datetime(date_ref_str)
    
    #Conversion des colonnes dates
    date_cols = ['impaye_date_debut_action', 'impaye_date_fin_action']
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors='coerce')
        
    # On ne garde que les actions qui ont commencé AVANT la date de référence
    # pour ne pas lire le futur (Data Leakage)
    df = df[df['impaye_date_debut_action'] < date_reference]

    #Calcul du Score de Gravité
    gravite_map = {
        '1er Impayé': 1,
        '2ème Impayé': 2,
        '1ere lettre de relance': 3,
        'Mise en demeure': 4,
        'Suspension de garanties': 5,
        'Annonce du contentieux': 6,
        'En recouvrement': 7
    }
    df['gravite_score'] = df['impaye_type_action'].map(gravite_map).fillna(0)

    # Indicateur : Impayé Actif
    # Un impayé est actif si sa date de fin est NaT (jamais fini) 
    # OU si sa date de fin est postérieure à notre date de référence
    cond_pas_fini = df['impaye_date_fin_action'].isna()
    cond_fini_plus_tard = df['impaye_date_fin_action'] > date_reference
    
    df['impaye_actif'] = np.where(cond_pas_fini | cond_fini_plus_tard, 1, 0)

    # Agrégation par client
    df_agg = df.groupby('client_code').agg({
        'impaye_numero_dossier': 'count',             
        'impaye_montant_cotisation_impayee': ['sum', 'mean', 'max'], 
        'impaye_date_debut_action': 'max',            
        'gravite_score': 'max',                       
        'impaye_actif': 'max'                         
    })

    
    df_agg.columns = [
        'nb_impayes_historique', 
        'montant_total_impayes', 
        'montant_moyen_impayes', 
        'montant_max_impayes', 
        'date_dernier_impaye', 
        'gravite_max_atteinte',
        'est_en_impaye_actuellement'
    ]
    
    
    df_agg = df_agg.reset_index()

    #Calcul de la Récence (jours depuis le dernier problème)
    df_agg['jours_depuis_dernier_impaye'] = (date_reference - df_agg['date_dernier_impaye']).dt.days

    # Nettoyage
    df_agg = df_agg.drop(columns=['date_dernier_impaye'])
    
    # Remplissage des NaN éventuels 
    cols_montants = ['montant_total_impayes', 'montant_moyen_impayes', 'montant_max_impayes']
    df_agg[cols_montants] = df_agg[cols_montants].fillna(0)
    
    return df_agg



##### Consommations ##########
def generer_features_conso(df_input, date_ref, date_debut_s1, date_debut_s2):
    """
    Génère les features de consommation avec une fenêtre glissante (Split S1/S2).
    
    Arguments:
    - df_input : DataFrame des consommations
    - date_ref : La date de référence pour le calcul de récence (ex: '2023-12-01')
    - date_debut_s1 : Début de la période historique (ex: '2022-12-01')
    - date_debut_s2 : Début de la période récente (ex: '2023-06-01')
    """
    
    df = df_input.copy()
    
    #Conversion des dates en objets datetime
    date_reference = pd.to_datetime(date_ref)
    d_s1 = pd.to_datetime(date_debut_s1)
    d_s2 = pd.to_datetime(date_debut_s2)
    
    # Conversion de la colonne temporelle du dataset
    df['date_dt'] = pd.to_datetime(df['annee_mois_paiement'], format='%Y-%m')
    
    # On ne garde que les données antérieures à la date de référence
    df = df[(df['date_dt'] >= d_s1) & (df['date_dt'] < date_reference)]

    #Semestres S1 et S2
    mask_s1 = (df['date_dt'] >= d_s1) & (df['date_dt'] < d_s2)
    mask_s2 = (df['date_dt'] >= d_s2)

    #Frais réels par période
    df['frais_S1'] = np.where(mask_s1, df['frais_reels'], 0)
    df['frais_S2'] = np.where(mask_s2, df['frais_reels'], 0)

    # Agrégation par Client
    features = df.groupby('client_code').agg(
        total_frais_12m=('frais_reels', 'sum'),
        total_rac_12m=('reste_a_charge', 'sum'),
        
        sum_frais_s1=('frais_S1', 'sum'),
        sum_frais_s2=('frais_S2', 'sum'),
        
        derniere_date_activite=('date_dt', 'max'),
        nb_mois_actifs=('annee_mois_paiement', 'nunique')
    )

    
    # Récence en mois (par rapport à la date_reference fournie en argument)
    features['recence_mois'] = (date_reference.year - features['derniere_date_activite'].dt.year) * 12 + \
                               (date_reference.month - features['derniere_date_activite'].dt.month)

    # Tendance d'évolution : (S2 - S1) / (S1 + 1)
    features['tendance_evolution'] = (features['sum_frais_s2'] - features['sum_frais_s1']) / (features['sum_frais_s1'] + 1)

    # Taux de Reste à Charge
    features['taux_rac'] = features['total_rac_12m'] / (features['total_frais_12m'] + 1)

    
    features = features.drop(columns=['derniere_date_activite'])
    features = features.reset_index()
    
    return features

## reclamations #####
def generer_features_reclamations(df_input, date_ref_str):
    """
    Génère les features agrégées de réclamations à une date de référence.
    Gère le statut (Clos/En cours) dynamiquement par rapport à la date de référence.
    
    Arguments:
    - df_input : DataFrame brut des réclamations
    - date_ref_str : Date de référence (ex: '2023-12-01')
    """
    
    df = df_input.copy()
    date_reference = pd.to_datetime(date_ref_str)
    
    #Conversion des dates
    date_cols = ['recla_date_reception', 'recla_date_cloture']
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors='coerce')
        
    # On ne garde que ce qui a commencé AVANT la date de référence
    df = df[df['recla_date_reception'] < date_reference]

    # Une récla est close SEULEMENT si sa date de clôture existe ET est antérieure à la date de ref.
    # Sinon, pour le modèle, elle est encore en cours.
    cond_clos = (df['recla_date_cloture'].notna()) & (df['recla_date_cloture'] <= date_reference)
    df['est_clos_date_ref'] = np.where(cond_clos, 1, 0)

    # Calcul de la durée de traitement
    # Si clos : Date Clôture - Date Réception
    # Si en cours : Date Référence - Date Réception
    df['duree_traitement'] = np.where(
        df['est_clos_date_ref'] == 1,
        (df['recla_date_cloture'] - df['recla_date_reception']).dt.days,
        (date_reference - df['recla_date_reception']).dt.days
    )
    
    # Nettoyage des durées négatives (erreurs de saisie potentielles)
    df['duree_traitement'] = df['duree_traitement'].clip(lower=0)

    # Feature Engineering (Gravité & Sentiment)
    # Sensibilité
    df['is_sensible'] = df['recla_est_sensible'].astype(str).apply(lambda x: 1 if 'oui' in x.lower() else 0)
    
    # Score de gravité
    gravite_map = {
        'Gestion du contrat': 1,
        'Souscription du contrat (hors prime)': 2,
        'Prime / Cotisation': 3,
        'Sinistre / Prise en charge': 4,
        'Résiliation / Fin de contrat': 5
    }
    df['gravite_score'] = df['recla_motif_acpr'].map(gravite_map).fillna(3)
    
    # Bonus si sensible
    df.loc[df['is_sensible'] == 1, 'gravite_score'] += 2
    
    # Frustration (Sentiment Analysis basique)
    df['is_negative'] = df['recla_solution_trouvee'].astype(str).apply(lambda x: 1 if 'negative' in x.lower() else 0)

    #Création des variables pivots pour comptage
    df['cnt_sinistre'] = (df['recla_motif_acpr'] == 'Sinistre / Prise en charge').astype(int)
    df['cnt_resiliation'] = (df['recla_motif_acpr'] == 'Résiliation / Fin de contrat').astype(int)
    df['cnt_en_cours'] = (df['est_clos_date_ref'] == 0).astype(int)

    # Agrégation par Client
    df_agg = df.groupby('client_code').agg(
        nb_reclamations=('recla_date_reception', 'count'),
        date_derniere_recla=('recla_date_reception', 'max'),
        
        nb_sinistres=('cnt_sinistre', 'sum'),
        nb_resili_demandes=('cnt_resiliation', 'sum'),
        nb_sensibles=('is_sensible', 'sum'),
        nb_reponses_negatives=('is_negative', 'sum'),
        nb_en_cours=('cnt_en_cours', 'sum'),
        
        gravite_max=('gravite_score', 'max'),
        duree_traitement_moy=('duree_traitement', 'mean')
    )

    #Post-Processing
    df_agg = df_agg.reset_index()
    
    # Récence : Jours depuis la dernière plainte
    df_agg['jours_depuis_derniere_recla'] = (date_reference - df_agg['date_derniere_recla']).dt.days
    
    # Nettoyage final
    df_agg = df_agg.drop(columns=['date_derniere_recla'])
    df_agg = df_agg.fillna(0)
    
    return df_agg



##### Appliquer les fonctions #############

for set_name in ['train', 'val', 'eval']:
    
    #dataframes
    df_conso = datasets[set_name]['consommations']
    df_impaye = datasets[set_name]['impayes']
    df_recla = datasets[set_name]['reclamations']
    
    # On définit la date de référence selon le set (2023 pour train, 2024 pour val/eval)
    date_ref = '2023-12-01' if set_name == 'train' else '2024-12-01'
    date_s1 = '2022-12-01' if set_name == 'train' else '2023-12-01'
    date_s2 = '2023-06-01' if set_name == 'train' else '2024-06-01'
    
    print(f"Création des features pour {set_name} (Ref: {date_ref})...")
    
    #Features Conso
    feat_conso = generer_features_conso(df_conso, date_ref, date_s1, date_s2)
    feat_conso.to_csv(f"s3://projet-bdc-alptis-g1/data/processed/{set_name}_consommations_traitees.csv", index=False)
    #Features Impayés
    feat_impayes = generer_features_impayes(df_impaye, date_ref)
    feat_impayes.to_csv(f"s3://projet-bdc-alptis-g1/data/processed/{set_name}_impayes_traitees.csv", index=False)

    #Features Réclamations
    feat_recla = generer_features_reclamations(df_recla, date_ref)
    feat_recla.to_csv(f"s3://projet-bdc-alptis-g1/data/processed/{set_name}_recla_traitees.csv", index=False)

    #Portefeuille


    # Sauvegarde dans le dictionnaire pour usage ultérieur
    datasets[set_name]['features_conso'] = feat_conso
    datasets[set_name]['features_impayes'] = feat_impayes
    datasets[set_name]['features_recla'] = feat_recla

print("Traitement terminé pour tous les sets.")

