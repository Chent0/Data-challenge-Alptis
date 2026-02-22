import os
import pickle
import pandas as pd
import s3fs
from dotenv import load_dotenv

# Load variables from the .env file
load_dotenv()

class S3Manager:
    """Manages S3 connections and file operations."""
    
    def __init__(self):
        endpoint_url = "https://" + os.environ.get("AWS_S3_ENDPOINT", "")
        self.fs = s3fs.S3FileSystem(
            client_kwargs={'endpoint_url': endpoint_url},
            key=os.environ.get('AWS_ACCESS_KEY_ID'),
            secret=os.environ.get('AWS_SECRET_ACCESS_KEY'),
            token=os.environ.get('AWS_SESSION_TOKEN')
        )

    def load_csv(self, path: str, sep: str = ";") -> pd.DataFrame:
        with self.fs.open(path, mode="rb") as f:
            return pd.read_csv(f, sep=sep)

    def save_csv(self, df: pd.DataFrame, path: str, index: bool = False):
        with self.fs.open(path, mode="wb") as f:
            df.to_csv(f, sep=";", index=index)

    def file_exists(self, path: str) -> bool:
        return self.fs.exists(path)

    def load_pickle(self, path: str):
        with self.fs.open(path, mode="rb") as f:
            return pickle.load(f)

    def save_pickle(self, obj, path: str):
        with self.fs.open(path, mode="wb") as f:
            pickle.dump(obj, f)