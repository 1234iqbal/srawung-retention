"""
Functions to load the dataset and prepare employee data for prediction.
"""
import numpy as np
import pandas as pd

from src.config import CATEGORICAL, DATA_PATH, FEATURES, NUMERIC, SALARY_COL, TARGET

LEVEL_FROM_TEXT = {"staf": 1, "senior": 2, "kepala": 2, "supervisor": 3, "manajer": 3}
YES_NO = {"ya": "Ya", "y": "Ya", "yes": "Ya", "tidak": "Tidak", "t": "Tidak", "no": "Tidak"}
MARITAL_STATUS = {"lajang": "Lajang", "belum menikah": "Lajang", "menikah": "Menikah", "cerai": "Cerai"}


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Load the Indonesian-language employee dataset."""
    return pd.read_csv(path)


def split_xy(df: pd.DataFrame):
    """
    Split the data into:
    - X: employee characteristics (age, overtime, job satisfaction, ...)
    - y: the target (1 = resigned, 0 = stayed)
    """
    return df[FEATURES], (df[TARGET] == "Ya").astype(int)


def typical_profile(X: pd.DataFrame) -> dict:
    """Typical value per factor: median for numeric, most frequent value for categorical."""
    profile = {col: float(X[col].median()) for col in NUMERIC}
    profile.update({col: X[col].mode()[0] for col in CATEGORICAL})
    return profile


def prepare_upload(raw: pd.DataFrame, defaults: dict) -> tuple[pd.DataFrame, list]:
    """
    Prepare uploaded CSV data for the model. Columns follow the dataset format,
    with salary in Rupiah (column Gaji_Bulanan_Rp).
    Returns (prediction_ready_data, auto_filled_columns).
    """
    df = raw.copy()

    def norm(col, mapping):
        if col in df:
            df[col] = df[col].astype(str).str.strip().str.lower().map(mapping)

    norm("Sering_Lembur", YES_NO)
    norm("Melayani_Pelanggan", YES_NO)
    norm("Status_Pernikahan", MARITAL_STATUS)

    if "Level" in df:
        as_num = pd.to_numeric(df["Level"], errors="coerce")
        as_text = df["Level"].astype(str).str.lower().map(
            lambda t: next((v for k, v in LEVEL_FROM_TEXT.items() if k in t), np.nan)
        )
        df["Level"] = as_num.fillna(as_text).clip(1, 3)

    if SALARY_COL in df and not pd.api.types.is_numeric_dtype(df[SALARY_COL]):
        # text such as "Rp 2.500.000" or "2,500,000" -> 2500000
        df[SALARY_COL] = pd.to_numeric(
            df[SALARY_COL].astype(str).str.replace(r"[^\d]", "", regex=True), errors="coerce"
        )

    filled = [f for f in FEATURES if f not in df.columns or df[f].isna().all()]
    for feat in FEATURES:
        if feat not in df.columns:
            df[feat] = defaults[feat]
        df[feat] = df[feat].fillna(defaults[feat])
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(defaults[col])
    return df[FEATURES], filled
