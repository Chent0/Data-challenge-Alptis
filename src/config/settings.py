"""Configuration settings for the data pipeline."""

CATEGORIES = ['consommations', 'impayes', 'reclamations', 'interactions']
OUTPUT_DIR = "s3://projet-bdc-alptis-g1/data/processed"
EMBEDDINGS_DIR = "s3://projet-bdc-alptis-g1/data/embeddings"

PIPELINE_CONFIG = {
    'train': {
        'bucket': "s3://projet-bdc-data/alptis/training", 
        'prefix': 'apprentissage', 
        'date': '2023_11',
        'date_ref': '2023-12-01',
        'date_s1': '2022-12-01',
        'date_s2': '2023-06-01'
    },
    'val': {
        'bucket': "s3://projet-bdc-data/alptis/validation",   
        'prefix': 'validation',    
        'date': '2024_11',
        'date_ref': '2024-12-01',
        'date_s1': '2023-12-01',
        'date_s2': '2024-06-01'
    },
    'eval': {
        'bucket': "s3://projet-bdc-data/alptis/evaluation",  
        'prefix': 'evaluation',    
        'date': '2024_11',
        'date_ref': '2024-12-01',
        'date_s1': '2023-12-01',
        'date_s2': '2024-06-01'
    }
}