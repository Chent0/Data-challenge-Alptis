import numpy as np
import pandas as pd
from .base import FeatureEngineer

class ImpayesEngineer(FeatureEngineer):
    """Calculates features for unpaid bills."""
    
    def transform(self, df_input: pd.DataFrame) -> pd.DataFrame:
        df = df_input.copy()
        date_cols = ['impaye_date_debut_action', 'impaye_date_fin_action']
        
        for col in date_cols:
            df[col] = pd.to_datetime(df[col], errors='coerce')
            
        df = df[df['impaye_date_debut_action'] < self.date_ref]

        gravite_map = {
            '1er Impayé': 1, '2ème Impayé': 2, '1ere lettre de relance': 3,
            'Mise en demeure': 4, 'Suspension de garanties': 5,
            'Annonce du contentieux': 6, 'En recouvrement': 7
        }
        df['gravite_score'] = df['impaye_type_action'].map(gravite_map).fillna(0)

        is_not_finished = df['impaye_date_fin_action'].isna()
        finishes_later = df['impaye_date_fin_action'] > self.date_ref
        df['impaye_actif'] = np.where(is_not_finished | finishes_later, 1, 0)

        df_agg = df.groupby('client_code').agg(
            nb_impayes_historique=('impaye_numero_dossier', 'count'),
            montant_total_impayes=('impaye_montant_cotisation_impayee', 'sum'),
            montant_moyen_impayes=('impaye_montant_cotisation_impayee', 'mean'),
            montant_max_impayes=('impaye_montant_cotisation_impayee', 'max'),
            date_dernier_impaye=('impaye_date_debut_action', 'max'),
            gravite_max_atteinte=('gravite_score', 'max'),
            est_en_impaye_actuellement=('impaye_actif', 'max')
        ).reset_index()

        df_agg['jours_depuis_dernier_impaye'] = (self.date_ref - df_agg['date_dernier_impaye']).dt.days
        df_agg = df_agg.drop(columns=['date_dernier_impaye'])
        
        cols_montants = ['montant_total_impayes', 'montant_moyen_impayes', 'montant_max_impayes']
        df_agg[cols_montants] = df_agg[cols_montants].fillna(0)
        
        return df_agg