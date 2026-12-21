import pandas as pd

from .constants import TARGET_NAME


def erase_invalid_riskscores(data: pd.DataFrame) -> pd.DataFrame:
    invalid_scores = [-9_999_999, 10_000_000]
    valid = data[TARGET_NAME].notna() & ~data[TARGET_NAME].isin(invalid_scores)
    return data.loc[valid].copy()
