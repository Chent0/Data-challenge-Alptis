import numpy as np
import pandas as pd
from .base import FeatureEngineer

class ReclamationsEngineer(FeatureEngineer):
    """Calculates features for formal complaints."""
    
    def transform(self, df_input: pd.DataFrame) -> pd.DataFrame:
        df = df_input.copy()
        date_cols = ['recla_date_reception', 'recla_date_cloture']
        
        for col in date_cols:
            df[col] = pd.to_datetime(df[col], errors='coerce')
            
        df = df[df['recla_date_reception'] < self.date_ref]

        is_closed = (df['recla_date_cloture'].notna()) & (df['recla_date_cloture'] <= self.date_ref)
        df['est_clos_date_ref'] = np.where(is_closed, 1, 0)

        df['duree_traitement'] = np.where(
            df['est_clos_date_ref'] == 1,
            (df['recla_date_cloture'] - df['recla_date_reception']).dt.days,
            (self.date_ref - df['recla_date_reception']).dt.days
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
        ).reset_index()

        df_agg['jours_depuis_derniere_recla'] = (self.date_ref - df_agg['date_derniere_recla']).dt.days
        df_agg = df_agg.drop(columns=['date_derniere_recla'])
        
        return df_agg.fillna(0)