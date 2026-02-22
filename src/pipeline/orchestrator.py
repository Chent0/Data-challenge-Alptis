from src.utils.s3_client import S3Manager
from src.config.settings import PIPELINE_CONFIG, CATEGORIES, OUTPUT_DIR
from src.features.consommations import ConsommationsEngineer
from src.features.impayes import ImpayesEngineer
from src.features.reclamations import ReclamationsEngineer
from src.features.interactions import InteractionsEngineer

class ChurnDataPipeline:
    """Runs the feature engineering pipeline across all splits."""
    
    def __init__(self):
        self.s3 = S3Manager()

    def run(self):
        print("Starting data pipeline.")

        for split, conf in PIPELINE_CONFIG.items():
            print(f"\nProcessing split: {split.upper()}")
            
            engineers = {
                'consommations': ConsommationsEngineer(conf['date_ref'], conf['date_s1'], conf['date_s2']),
                'impayes': ImpayesEngineer(conf['date_ref']),
                'reclamations': ReclamationsEngineer(conf['date_ref']),
                'interactions': InteractionsEngineer(conf['date_ref'], self.s3, split)
            }

            for cat in CATEGORIES:
                file_name = f"{conf['prefix']}_{cat}_{conf['date']}.csv"
                full_path = f"{conf['bucket']}/{file_name}"

                try:
                    df_raw = self.s3.load_csv(full_path)
                    print(f"Loaded {cat} ({len(df_raw)} rows).")

                    df_features = engineers[cat].transform(df_raw)
                    
                    out_path = f"{OUTPUT_DIR}/{split}_{cat}_traitees.csv"
                    self.s3.save_csv(df_features, out_path)
                    print(f"Saved {cat} features to S3.")

                except FileNotFoundError:
                    print(f"File {full_path} not found. Skipping.")
                except Exception as e:
                    print(f"Failed to process {cat} in {split}. Error: {e}")

        print("\nPipeline execution complete.")