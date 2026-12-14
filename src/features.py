"""Feature builders shared by training and the API, so both see identical inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["issue", "sub_issue", "sub_product", "company", "channel", "tags"]
NUMERIC = ["company_hist_cases_log", "company_hist_monetary_rate", "company_hist_nonmonetary_rate",
           "narrative_chars_log"]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["company_hist_cases_log"] = np.log1p(df["company_hist_cases"].astype(float))
    df["narrative_chars_log"] = np.log1p(df["narrative_chars"].astype(float))
    for c in CATEGORICAL:
        df[c] = df[c].fillna("Unknown").astype(str)
    return df


def structured_transformer() -> list:
    return [
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ]


def _tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50_000,
                           sublinear_tf=True, stop_words="english")


def tfidf_transformer() -> ColumnTransformer:
    """Baseline: TF-IDF on the narrative + structured fields."""
    return ColumnTransformer([("text", _tfidf(), "narrative")] + structured_transformer())


def text_only_transformer() -> ColumnTransformer:
    """Ablation: narrative text only (TF-IDF), no structured fields."""
    return ColumnTransformer([("text", _tfidf(), "narrative")])


def structured_only_transformer() -> ColumnTransformer:
    """Ablation: structured fields only (issue, company, history...), no text."""
    return ColumnTransformer(structured_transformer())


def embedding_transformer(emb_cols: list[str]) -> ColumnTransformer:
    """Embedding approach: sentence-embedding vector of the narrative + the same structured fields."""
    return ColumnTransformer([("emb", "passthrough", emb_cols)] + structured_transformer())
