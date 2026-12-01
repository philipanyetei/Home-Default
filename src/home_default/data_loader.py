"""Load raw CSVs once and cache them as Parquet in data/interim (10-20x faster re-reads)."""
from __future__ import annotations

import pandas as pd

from .config import DATA_INTERIM, DATA_RAW, RAW_TABLES


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    """Shrink memory: float64->float32, int64->smallest int, low-cardinality text->category."""
    for col in df.select_dtypes("float64").columns:
        df[col] = df[col].astype("float32")
    for col in df.select_dtypes("int64").columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    for col in df.select_dtypes("object").columns:
        if df[col].nunique(dropna=True) < 0.5 * len(df):
            df[col] = df[col].astype("category")
    return df


def load_raw(name: str, use_cache: bool = True) -> pd.DataFrame:
    """Read one raw table by name (see config.RAW_TABLES).

    - Skips malformed lines (installments_payments.csv ends with a truncated row).
    - Drops the unnamed export-index column found in the application files.
    """
    cache = DATA_INTERIM / f"{name}.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)

    df = pd.read_csv(DATA_RAW / RAW_TABLES[name], engine="pyarrow", on_bad_lines="skip")
    unnamed = [c for c in df.columns if c == "" or c.startswith("Unnamed")]
    df = df.drop(columns=unnamed)
    df = _downcast(df)
    df.to_parquet(cache, index=False)
    return df


def count_raw_lines(name: str) -> int:
    """Data lines in the raw CSV (excluding header) — used to report rows lost to parsing."""
    with open(DATA_RAW / RAW_TABLES[name], "rb") as fh:
        return sum(1 for _ in fh) - 1
