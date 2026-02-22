import pandas as pd

class FeatureEngineer:
    """Base class for all feature engineers."""
    def __init__(self, date_ref: str):
        self.date_ref = pd.to_datetime(date_ref)

    def transform(self, df_input: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError("Subclasses must implement the transform method.")
        