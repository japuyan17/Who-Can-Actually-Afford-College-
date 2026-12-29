import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import BURDEN_HOURS, CATEGORICAL, LOW_INCOME_CEILING, NUMERIC, PROCESSED, SEED


def model_table():
    df = pd.read_csv(PROCESSED / "institutions_clean.csv")
    df = df[df.income_ceiling == LOW_INCOME_CEILING].dropna(subset=["net_price", "weekly_hours"])
    df["high_burden"] = (df.weekly_hours > BURDEN_HOURS).astype(int)
    return df.reset_index(drop=True)


def split(df):
    # campuses sharing a name stay on the same side of the split
    train_i, test_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(df, groups=df.institution))
    return df.iloc[train_i], df.iloc[test_i]


def preprocessor():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), CATEGORICAL),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
    ], sparse_threshold=0)
