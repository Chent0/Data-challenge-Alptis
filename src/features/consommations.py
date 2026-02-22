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

        features = df.groupby('client_code').agg(
            total_frais_12m=('frais_reels', 'sum'),
            total_rac_12m=('reste_a_charge', 'sum'),
            sum_frais_s1=('frais_S1', 'sum'),
            sum_frais_s2=('frais_S2', 'sum'),
            derniere_date_activite=('date_dt', 'max'),
            nb_mois_actifs=('annee_mois_paiement', 'nunique')
        ).reset_index()

        features['recence_mois'] = (self.date_ref.year - features['derniere_date_activite'].dt.year) * 12 + \
                                   (self.date_ref.month - features['derniere_date_activite'].dt.month)
        
        features['tendance_evolution'] = (features['sum_frais_s2'] - features['sum_frais_s1']) / (features['sum_frais_s1'] + 1)
        features['taux_rac'] = features['total_rac_12m'] / (features['total_frais_12m'] + 1)

        return features.drop(columns=['derniere_date_activite'])