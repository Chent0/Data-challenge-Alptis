import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from .base import FeatureEngineer
from src.utils.s3_client import S3Manager
from src.config.settings import EMBEDDINGS_DIR

class InteractionsEngineer(FeatureEngineer):
    """Processes customer interactions and applies NLP to emails."""
    
    def __init__(self, date_ref: str, s3_manager: S3Manager, split_name: str):
        super().__init__(date_ref)
        self.s3 = s3_manager
        self.split_name = split_name
        self.embedding_path = f"{EMBEDDINGS_DIR}/{split_name}_mail_to_embedding.pkl"
        self.pca_model_path = f"{EMBEDDINGS_DIR}/pca_model.pkl"

    def _clean_text(self, df: pd.DataFrame) -> pd.DataFrame:
        df['text_clean'] = df['interaction_texte_mail'].fillna('').str.lower()
        df['text_clean'] = df['text_clean'].str.normalize('NFKD')\
            .str.encode('ascii', errors='ignore')\
            .str.decode('utf-8')
        return df

    def _apply_regex(self, df: pd.DataFrame) -> pd.DataFrame:
        price_pattern = r'\b(?:cher|augmentation|tarif|prime|hausse|trop)\b'
        comp_pattern = r'\b(?:devis|comparatif|ailleurs|concurrence|moins cher)\b'
        depart_pattern = r'\b(?:resilier|resiliation|loi hamon|cloture|quitter|fin de contrat)\b'

        df['has_price'] = df['text_clean'].str.contains(price_pattern, regex=True, na=False).astype(int)
        df['has_competition'] = df['text_clean'].str.contains(comp_pattern, regex=True, na=False).astype(int)
        df['has_departure'] = df['text_clean'].str.contains(depart_pattern, regex=True, na=False).astype(int)
        return df

    def _generate_embeddings(self, df: pd.DataFrame) -> tuple:
        unique_mails = df['interaction_texte_mail'].dropna().unique().tolist()
        
        if self.s3.file_exists(self.embedding_path):
            print(f"Loading embeddings from S3 for {self.split_name}.")
            mail_to_embedding = self.s3.load_pickle(self.embedding_path)
        else:
            print(f"Calculating embeddings for {self.split_name}. Please wait.")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2', device=device)
            raw_embeddings = model.encode(unique_mails, show_progress_bar=True, batch_size=32)
            
            mail_to_embedding = dict(zip(unique_mails, raw_embeddings))
            self.s3.save_pickle(mail_to_embedding, self.embedding_path)

        embeddings_matrix = np.array([mail_to_embedding[mail] for mail in unique_mails])
        return unique_mails, embeddings_matrix

    def _apply_pca(self, df: pd.DataFrame) -> pd.DataFrame:
        if df['interaction_texte_mail'].isna().all():
            return df
            
        unique_mails, embeddings_matrix = self._generate_embeddings(df)
        
        if self.split_name == 'train':
            # Fit and save the PCA model on training data
            pca = PCA(n_components=5)
            pca_results = pca.fit_transform(embeddings_matrix)
            self.s3.save_pickle(pca, self.pca_model_path)
        else:
            # Load and apply the existing PCA model for val and eval
            if self.s3.file_exists(self.pca_model_path):
                pca = self.s3.load_pickle(self.pca_model_path)
                pca_results = pca.transform(embeddings_matrix)
            else:
                raise FileNotFoundError("PCA model not found. Please run the train split first.")
        
        semantic_cols = [f'semantic_axis_{i+1}' for i in range(5)]
        df_semantic = pd.DataFrame(pca_results, columns=semantic_cols)
        df_semantic['interaction_texte_mail'] = unique_mails
        
        df = pd.merge(df, df_semantic, on='interaction_texte_mail', how='left')
        for col in semantic_cols:
            df[col] = df[col].fillna(0)
            
        return df

    def transform(self, df_input: pd.DataFrame) -> pd.DataFrame:
        df = df_input.copy()
        df['interaction_date'] = pd.to_datetime(df['interaction_date'])
        
        df = df[df['interaction_date'] < self.date_ref]
        df = self._clean_text(df)
        df = self._apply_regex(df)

        date_3m = self.date_ref - pd.Timedelta(days=90)
        df['is_recent_3m'] = (df['interaction_date'] >= date_3m).astype(int)

        df = self._apply_pca(df)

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

        df_agg.columns = [
            f"{col}_{stat}" if isinstance(stat, str) and stat != '<lambda>' else col 
            for col, stat in df_agg.columns
        ]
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

        df_agg['interaction_recency_days'] = (self.date_ref - df_agg['interaction_last_date']).dt.days
        df_agg['interaction_tenure_days'] = (self.date_ref - df_agg['interaction_first_date']).dt.days

        intervals = np.maximum(df_agg['interaction_total_volume'] - 1, 1)
        df_agg['interaction_avg_days_between'] = (
            df_agg['interaction_tenure_days'] - df_agg['interaction_recency_days']
        ) / intervals

        total_vol = df_agg['interaction_total_volume']
        df_agg['interaction_rate_complaints'] = df_agg['interaction_complaints'] / total_vol
        df_agg['interaction_rate_internal'] = df_agg['interaction_internal'] / total_vol
        df_agg['interaction_velocity_ratio'] = df_agg['interaction_volume_3m'] / total_vol
        df_agg['interaction_comparison_flag'] = (df_agg['has_competition_sum'] > 0).astype(int)

        cols_to_drop = ['interaction_last_date', 'interaction_first_date']
        return df_agg.drop(columns=cols_to_drop)