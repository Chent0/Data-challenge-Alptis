import numpy as np
import pandas as pd
from .base import FeatureEngineer

class ConsommationsEngineer(FeatureEngineer):
    """Calculates features for health claims and usage."""
    
    def __init__(self, date_ref: str, date_s1: str, date_s2: str):
        super().__init__(date_ref)
        self.d_s1 = pd.to_datetime(date_s1)
        self.d_s2 = pd.to_datetime(date_s2)
        
    def transform(self, df_input: pd.DataFrame) -> pd.DataFrame:
        df = df_input.copy()
        df['date_dt'] = pd.to_datetime(df['annee_mois_paiement'], format='%Y-%m')
        
        df = df[(df['date_dt'] >= self.d_s1) & (df['date_dt'] < self.date_ref)]

        mask_s1 = (df['date_dt'] >= self.d_s1) & (df['date_dt'] < self.d_s2)
        mask_s2 = (df['date_dt'] >= self.d_s2)

        df['frais_S1'] = np.where(mask_s1, df['frais_reels'], 0)
        df['frais_S2'] = np.where(mask_s2, df['frais_reels'], 0)

        agg_dict = {
            'nb_decomptes': 'sum',
            'frais_reels': 'sum',
            'reste_a_charge': 'sum',
            'date_dt': 'max',
            'annee_mois_paiement': 'nunique',
            'frais_S1': 'sum',
            'frais_S2': 'sum'
            }

        for cat in ['hospitalisation', 'soins_medicaux', 'pharmacie', 'optique', 'dentaire', 'divers']:
            agg_dict[f'frais_reels_{cat}'] = 'sum'
            agg_dict[f'reste_a_charge_{cat}'] = 'sum'
            agg_dict[f'nb_decomptes_{cat}'] = 'sum'

        #Agrégation
        features = df.groupby('client_code').agg(agg_dict).reset_index()
        features = features.rename(columns={
            'frais_reels': 'total_frais_12m',
            'reste_a_charge': 'total_rac_12m',
            'date_dt': 'derniere_date_activite',
            'annee_mois_paiement': 'nb_mois_actifs',
            'frais_S1': 'sum_frais_s1',
            'frais_S2': 'sum_frais_s2'
        })

        features['recence_mois'] = (self.date_ref.year - features['derniere_date_activite'].dt.year) * 12 + \
                                   (self.date_ref.month - features['derniere_date_activite'].dt.month)
        
        features['tendance_evolution'] = (features['sum_frais_s2'] - features['sum_frais_s1'])
        features['taux_rac'] = features['total_rac_12m'] / (features['total_frais_12m'] + 1)

        colonnes_a_remplir = [col for col in features.columns if col not in ['client_code', 'recence_mois']]
        features[colonnes_a_remplir] = features[colonnes_a_remplir].fillna(0)
    
        features = features.reset_index()

        return features.drop(columns=['derniere_date_activite'])