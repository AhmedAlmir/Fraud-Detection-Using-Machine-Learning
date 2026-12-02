"""Feature engineering shared by the notebook and the API.

Keeping this in ONE place guarantees that training and serving compute the
features identically (no train/serve skew).
"""
import pandas as pd

TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]

RAW_COLUMNS = ["type", "amount", "oldbalanceOrg", "newbalanceOrig",
               "oldbalanceDest", "newbalanceDest"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with the engineered balance features added.

    The saved pipeline selects the columns it needs by name, so computing a
    superset here is safe (unused columns are dropped by the ColumnTransformer).
    """
    df = df.copy()
    df["balanceDiffOriginal"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
    df["balanceDiffDestination"] = df["newbalanceDest"] - df["oldbalanceDest"]
    df["errorBalanceOrig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    return df
