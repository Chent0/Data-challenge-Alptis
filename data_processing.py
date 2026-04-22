import pandas as pd
import numpy as np
import s3fs
import os
import pickle
import torch
import warnings
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA

# Ignorer les warnings de pandas
warnings.filterwarnings('ignore')

S3_ENDPOINT_URL = "https://" + os.environ["AWS_S3_ENDPOINT"]
fs = s3fs.S3FileSystem(client_kwargs={'endpoint_url': S3_ENDPOINT_URL})

# Chargement des données
BUCKET_train = "s3://projet-bdc-data/alptis/training"
BUCKET_val   = "s3://projet-bdc-data/alptis/validation"
BUCKET_eval  = "s3://projet-bdc-data/alptis/evaluation"
OUTPUT_DIR   = "s3://projet-bdc-alptis-g1/data/processed"
EMBED_DIR    = "s3://projet-bdc-alptis-g1/data/embeddings"

# Configuration des chemins et des suffixes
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

categories = ['consommations', 'impayes', 'reclamations', 'interactions', 'portefeuille']
datasets = {}

print("Début du chargement des fichiers...")

for set_name, conf in config_sets.items():
    datasets[set_name] = {} 
    
    for cat in categories:
        file_name = f"{conf['prefix']}_{cat}_{conf['date']}.csv"
        full_path = f"{conf['bucket']}/{file_name}"
        
        try:
            print(f"Chargement de {set_name} - {cat} ...")
            
            with fs.open(full_path, mode="rb") as file_in:
                # low_memory=False pour éviter le DtypeWarning sur la base portefeuille (mix de str/int)
                datasets[set_name][cat] = pd.read_csv(file_in, sep=";", low_memory=False)
                
        except FileNotFoundError:
            print(f"ATTENTION : Le fichier {full_path} n'existe pas.")
        except Exception as e:
            print(f"Erreur lors du chargement de {full_path} : {e}")

print("\n--- Chargement terminé ! ---")


###### IMPAYES ##########
def generer_features_impayes(df_input, date_ref_str):
    df = df_input.copy()
    date_reference = pd.to_datetime(date_ref_str)
    
    date_cols = ['impaye_date_debut_action', 'impaye_date_fin_action']
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors='coerce')
        
    df = df[df['impaye_date_debut_action'] < date_reference]

    gravite_map = {
        '1er Impayé': 1, '2ème Impayé': 2, '1ere lettre de relance': 3,
        'Mise en demeure': 4, 'Suspension de garanties': 5,
        'Annonce du contentieux': 6, 'En recouvrement': 7
    }
    df['gravite_score'] = df['impaye_type_action'].map(gravite_map).fillna(0)

    cond_pas_fini = df['impaye_date_fin_action'].isna()
    cond_fini_plus_tard = df['impaye_date_fin_action'] > date_reference
    df['impaye_actif'] = np.where(cond_pas_fini | cond_fini_plus_tard, 1, 0)

    df_agg = df.groupby('client_code').agg({
        'impaye_numero_dossier': 'count',             
        'impaye_montant_cotisation_impayee': ['sum', 'mean', 'max'], 
        'impaye_date_debut_action': 'max',            
        'gravite_score': 'max',                       
        'impaye_actif': 'max'                         
    })

    df_agg.columns = [
        'nb_impayes_historique', 'montant_total_impayes', 'montant_moyen_impayes', 
        'montant_max_impayes', 'date_dernier_impaye', 'gravite_max_atteinte',
        'est_en_impaye_actuellement'
    ]
    df_agg = df_agg.reset_index()

    df_agg['jours_depuis_dernier_impaye'] = (date_reference - df_agg['date_dernier_impaye']).dt.days
    df_agg = df_agg.drop(columns=['date_dernier_impaye'])
    
    cols_montants = ['montant_total_impayes', 'montant_moyen_impayes', 'montant_max_impayes']
    df_agg[cols_montants] = df_agg[cols_montants].fillna(0)
    
    return df_agg


##### Consommations ##########
def generer_features_conso(df_input, date_ref, date_debut_s1, date_debut_s2):
    df = df_input.copy()
    date_reference = pd.to_datetime(date_ref)
    d_s1 = pd.to_datetime(date_debut_s1)
    d_s2 = pd.to_datetime(date_debut_s2)
    
    df['date_dt'] = pd.to_datetime(df['annee_mois_paiement'], format='%Y-%m')
    df = df[(df['date_dt'] >= d_s1) & (df['date_dt'] < date_reference)]

    mask_s1 = (df['date_dt'] >= d_s1) & (df['date_dt'] < d_s2)
    mask_s2 = (df['date_dt'] >= d_s2)

    df['frais_S1'] = np.where(mask_s1, df['frais_reels'], 0)
    df['frais_S2'] = np.where(mask_s2, df['frais_reels'], 0)

    features = df.groupby('client_code').agg(
        total_frais_12m=('frais_reels', 'sum'),
        total_rac_12m=('reste_a_charge', 'sum'),
        sum_frais_s1=('frais_S1', 'sum'),
        sum_frais_s2=('frais_S2', 'sum'),
        derniere_date_activite=('date_dt', 'max'),
        nb_mois_actifs=('annee_mois_paiement', 'nunique')
    )

    features['recence_mois'] = (date_reference.year - features['derniere_date_activite'].dt.year) * 12 + \
                               (date_reference.month - features['derniere_date_activite'].dt.month)
    features['tendance_evolution'] = (features['sum_frais_s2'] - features['sum_frais_s1']) / (features['sum_frais_s1'] + 1)
    features['taux_rac'] = features['total_rac_12m'] / (features['total_frais_12m'] + 1)
    
    features = features.drop(columns=['derniere_date_activite']).reset_index()
    return features


## Reclamations #####
def generer_features_reclamations(df_input, date_ref_str):
    df = df_input.copy()
    date_reference = pd.to_datetime(date_ref_str)
    
    date_cols = ['recla_date_reception', 'recla_date_cloture']
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors='coerce')
        
    df = df[df['recla_date_reception'] < date_reference]

    cond_clos = (df['recla_date_cloture'].notna()) & (df['recla_date_cloture'] <= date_reference)
    df['est_clos_date_ref'] = np.where(cond_clos, 1, 0)

    df['duree_traitement'] = np.where(
        df['est_clos_date_ref'] == 1,
        (df['recla_date_cloture'] - df['recla_date_reception']).dt.days,
        (date_reference - df['recla_date_reception']).dt.days
    )
    df['duree_traitement'] = df['duree_traitement'].clip(lower=0)

    df['is_sensible'] = df['recla_est_sensible'].astype(str).apply(lambda x: 1 if 'oui' in x.lower() else 0)
    
    gravite_map = {
        'Gestion du contrat': 1, 'Souscription du contrat (hors prime)': 2,
        'Prime / Cotisation': 3, 'Sinistre / Prise en charge': 4,
        'Résiliation / Fin de contrat': 5
    }
    df['gravite_score'] = df['recla_motif_acpr'].map(gravite_map).fillna(3)
    df.loc[df['is_sensible'] == 1, 'gravite_score'] += 2
    
    df['is_negative'] = df['recla_solution_trouvee'].astype(str).apply(lambda x: 1 if 'negative' in x.lower() else 0)

    df['cnt_sinistre'] = (df['recla_motif_acpr'] == 'Sinistre / Prise en charge').astype(int)
    df['cnt_resiliation'] = (df['recla_motif_acpr'] == 'Résiliation / Fin de contrat').astype(int)
    df['cnt_en_cours'] = (df['est_clos_date_ref'] == 0).astype(int)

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

    df_agg = df_agg.reset_index()
    df_agg['jours_depuis_derniere_recla'] = (date_reference - df_agg['date_derniere_recla']).dt.days
    df_agg = df_agg.drop(columns=['date_derniere_recla']).fillna(0)
    
    return df_agg


###### Interactions ##########
def generer_features_interactions(df_input, date_ref_str, set_name):
    df = df_input.copy()
    date_reference = pd.to_datetime(date_ref_str)
    df['interaction_date'] = pd.to_datetime(df['interaction_date'])
    
    df = df[df['interaction_date'] < date_reference]

    df['text_clean'] = df['interaction_texte_mail'].fillna('').str.lower()
    df['text_clean'] = df['text_clean'].str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('utf-8')

    price_pattern = r'\b(?:cher|augmentation|tarif|prime|hausse|trop)\b'
    comp_pattern = r'\b(?:devis|comparatif|ailleurs|concurrence|moins cher)\b'
    depart_pattern = r'\b(?:resilier|resiliation|loi hamon|cloture|quitter|fin de contrat)\b'

    df['has_price'] = df['text_clean'].str.contains(price_pattern, regex=True, na=False).astype(int)
    df['has_competition'] = df['text_clean'].str.contains(comp_pattern, regex=True, na=False).astype(int)
    df['has_departure'] = df['text_clean'].str.contains(depart_pattern, regex=True, na=False).astype(int)

    date_3m = date_reference - pd.Timedelta(days=90)
    df['is_recent_3m'] = (df['interaction_date'] >= date_3m).astype(int)

    if not df['interaction_texte_mail'].isna().all():
        unique_mails = df['interaction_texte_mail'].dropna().unique().tolist()
        embed_path = f"{EMBED_DIR}/{set_name}_mail_to_embedding.pkl"
        pca_path = f"{EMBED_DIR}/pca_model.pkl"
        
        if fs.exists(embed_path):
            print(f"   -> Chargement des embeddings depuis S3 ({set_name})")
            with fs.open(embed_path, 'rb') as f:
                mail_to_embedding = pickle.load(f)
        else:
            print(f"   -> Calcul des embeddings pour {set_name} (Patientez...)")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2', device=device)
            raw_embeddings = model.encode(unique_mails, show_progress_bar=True, batch_size=32)
            mail_to_embedding = dict(zip(unique_mails, raw_embeddings))
            with fs.open(embed_path, 'wb') as f:
                pickle.dump(mail_to_embedding, f)
                
        embeddings_matrix = np.array([mail_to_embedding[mail] for mail in unique_mails])
        
        if set_name == 'train':
            pca = PCA(n_components=5)
            pca_results = pca.fit_transform(embeddings_matrix)
            with fs.open(pca_path, 'wb') as f:
                pickle.dump(pca, f)
        else:
            if fs.exists(pca_path):
                with fs.open(pca_path, 'rb') as f:
                    pca = pickle.load(f)
                pca_results = pca.transform(embeddings_matrix)
            else:
                raise FileNotFoundError("Modèle PCA introuvable. Traitez le dataset 'train' en premier.")
                
        semantic_cols = [f'semantic_axis_{i+1}' for i in range(5)]
        df_semantic = pd.DataFrame(pca_results, columns=semantic_cols)
        df_semantic['interaction_texte_mail'] = unique_mails
        
        df = pd.merge(df, df_semantic, on='interaction_texte_mail', how='left')
        for col in semantic_cols:
            df[col] = df[col].fillna(0)
    
    agg_logic = {
        'interaction_date': ['count', 'max', 'min'],
        'is_recent_3m': ['sum'],
        'has_price': ['sum'],
        'has_competition': ['sum'],
        'has_departure': ['sum'],
        'interaction_est_transferee_service_reclamation': ['sum'],
        'interaction_est_externalisee': [lambda x: (x == 0).sum()]
    }
    
    semantic_cols = [c for c in df.columns if 'semantic_axis' in c]
    for col in semantic_cols:
        agg_logic[col] = ['mean', 'max', 'last']

    df_agg = df.sort_values('interaction_date').groupby('client_code').agg(agg_logic)
    df_agg.columns = [f"{col}_{stat}" if isinstance(stat, str) and stat != '<lambda>' else col for col, stat in df_agg.columns]
    df_agg = df_agg.reset_index()

    rename_map = {
        'interaction_date_count': 'interaction_total_volume',
        'interaction_date_max': 'interaction_last_date',
        'interaction_date_min': 'interaction_first_date',
        'is_recent_3m_sum': 'interaction_volume_3m',
        'interaction_est_transferee_service_reclamation_sum': 'interaction_complaints',
        'interaction_est_externalisee': 'interaction_internal'
    }
    df_agg = df_agg.rename(columns=rename_map)

    df_agg['interaction_recency_days'] = (date_reference - df_agg['interaction_last_date']).dt.days
    df_agg['interaction_tenure_days'] = (date_reference - df_agg['interaction_first_date']).dt.days
    intervals = np.maximum(df_agg['interaction_total_volume'] - 1, 1)
    df_agg['interaction_avg_days_between'] = (df_agg['interaction_tenure_days'] - df_agg['interaction_recency_days']) / intervals

    total_vol = df_agg['interaction_total_volume']
    df_agg['interaction_rate_complaints'] = df_agg['interaction_complaints'] / total_vol
    df_agg['interaction_rate_internal'] = df_agg['interaction_internal'] / total_vol
    df_agg['interaction_velocity_ratio'] = df_agg['interaction_volume_3m'] / total_vol
    df_agg['interaction_comparison_flag'] = (df_agg['has_competition_sum'] > 0).astype(int)

    return df_agg.drop(columns=['interaction_last_date', 'interaction_first_date'])


###### PORTEFEUILLE ##########

class SegmentationGarantie:
    """
    Classe pour créer des segments de garantie basés sur la prime moyenne.
    Elle est 'fit' sur le train pour éviter le data leakage, puis appliquée sur les autres sets.
    """
    def __init__(self, labels=('Eco','Standard','Confort','Premium')):
        self.labels = labels
        self.mapping_ = None

    def fit(self, df):
        garanties_stats = (
            df.groupby('client_garantie_base')
              .agg(prime_moy=('client_cotisations_annualisees_n', 'mean'))
              .sort_values('prime_moy')
        )
        garanties_stats['seg_garantie'] = pd.qcut(
            garanties_stats['prime_moy'],
            q=4,
            labels=self.labels,
            duplicates='drop'
        )
        self.mapping_ = garanties_stats[['seg_garantie']]
        return self

    def transform(self, df):
        df = df.merge(
            self.mapping_,
            left_on='client_garantie_base',
            right_index=True,
            how='left'
        )
        return df

def generer_features_portefeuille(df_input, date_ref_str):
    """
    Génère les features d'enrichissement de la table Portefeuille
    (Ancienneté, ratios financiers, instabilité courtiers)
    """
    df = df_input.copy()
    date_reference = pd.to_datetime(date_ref_str)
    
    # 1. Conversion des dates
    df["client_date_debut_effet_garantie"] = pd.to_datetime(
        df["client_date_debut_effet_garantie"], 
        errors="coerce"
    )
    
    # 2. Calcul de l'ancienneté (en jours) et extraction du mois
    df['anciennete_jours'] = (date_reference - df["client_date_debut_effet_garantie"]).dt.days
    df["mois_anniversaire"] = df["client_date_debut_effet_garantie"].dt.month

    # 3. Variations Cotisations
    df["variation_n_vs_n_1"] = df["client_cotisations_annualisees_n"] - df["client_cotisations_annualisees_n_moins1"]
    df["variation_n_vs_n_2"] = df["client_cotisations_annualisees_n"] - df["client_cotisations_annualisees_n_moins2"]
    
    df["ratio_n_sur_n_1"] = df["client_cotisations_annualisees_n"] / df["client_cotisations_annualisees_n_moins1"]
    df["ratio_n_sur_n_1"] = df["ratio_n_sur_n_1"].replace([np.inf, -np.inf], np.nan)

    # 4. Dynamique Courtier (Radiations et Affaires)
    df["delta_radiations_courtier"] = df["courtier_nb_radiations_n_moins1"] - df["courtier_nb_radiations_n_moins2"]
    
    df["ratio_radiations_affaires_n_1"] = df["courtier_nb_radiations_n_moins1"] / df["courtier_nb_affaires_n_moins1"]
    df["ratio_radiations_affaires_n_1"] = df["ratio_radiations_affaires_n_1"].replace([np.inf, -np.inf], np.nan)
    
    # 5. Instabilité Courtier
    df["changement_courtier"] = df["courtier_code_avant_changement_12_mois"].notna().astype(int)

    # Nettoyage Code Département (Utile pour jointures Open Data)
    if 'client_departement' in df.columns:
        df["client_departement"] = df["client_departement"].astype(str).str.zfill(2)

    return df


##### Application de la Pipeline #############

# Instance du segmenteur de garantie (à "fit" uniquement sur train)
seg_garantie = SegmentationGarantie()

for set_name in ['train', 'val', 'eval']:
    
    df_conso = datasets[set_name].get('consommations')
    df_impaye = datasets[set_name].get('impayes')
    df_recla = datasets[set_name].get('reclamations')
    df_inter = datasets[set_name].get('interactions')
    df_portefeuille = datasets[set_name].get('portefeuille')
    
    # On définit la date de référence selon le set (2023 pour train, 2024 pour val/eval)
    date_ref = '2023-12-01' if set_name == 'train' else '2024-12-01'
    date_s1 = '2022-12-01' if set_name == 'train' else '2023-12-01'
    date_s2 = '2023-06-01' if set_name == 'train' else '2024-06-01'
    
    print(f"Création des features pour {set_name} (Ref: {date_ref})...")
    
    # Portefeuille
    if df_portefeuille is not None:
        feat_portefeuille = generer_features_portefeuille(df_portefeuille, date_ref)
        
        # Application de la segmentation (Fit UNIQUEMENT sur Train)
        if set_name == 'train':
            seg_garantie.fit(feat_portefeuille)
        feat_portefeuille = seg_garantie.transform(feat_portefeuille)
        
        # Sauvegarde
        with fs.open(f"{OUTPUT_DIR}/{set_name}_portefeuille_traitees.csv", "wb") as f_out:
            feat_portefeuille.to_csv(f_out, sep=";", index=False)
        datasets[set_name]['features_portefeuille'] = feat_portefeuille

    # Consommations
    if df_conso is not None:
        feat_conso = generer_features_conso(df_conso, date_ref, date_s1, date_s2)
        with fs.open(f"{OUTPUT_DIR}/{set_name}_consommations_traitees.csv", "wb") as f_out:
            feat_conso.to_csv(f_out, sep=";", index=False)
        datasets[set_name]['features_conso'] = feat_conso

    # Impayés
    if df_impaye is not None:
        feat_impayes = generer_features_impayes(df_impaye, date_ref)
        with fs.open(f"{OUTPUT_DIR}/{set_name}_impayes_traitees.csv", "wb") as f_out:
            feat_impayes.to_csv(f_out, sep=";", index=False)
        datasets[set_name]['features_impayes'] = feat_impayes

    # Réclamations
    if df_recla is not None:
        feat_recla = generer_features_reclamations(df_recla, date_ref)
        with fs.open(f"{OUTPUT_DIR}/{set_name}_reclamations_traitees.csv", "wb") as f_out:
            feat_recla.to_csv(f_out, sep=";", index=False)
        datasets[set_name]['features_recla'] = feat_recla

    # Interactions
    if df_inter is not None:
        feat_inter = generer_features_interactions(df_inter, date_ref, set_name)
        with fs.open(f"{OUTPUT_DIR}/{set_name}_interactions_traitees.csv", "wb") as f_out:
            feat_inter.to_csv(f_out, sep=";", index=False)
        datasets[set_name]['features_interactions'] = feat_inter

print("Traitement terminé pour tous les sets.")


