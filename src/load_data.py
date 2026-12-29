import pandas as pd

from src.config import RAW


def load_affordability():
    return pd.read_excel(RAW / "affordability_gap.xlsx", na_values=[".", "null", " ", "{Not available}"])


def load_health_risk():
    return pd.read_csv(RAW / "health_risk.csv")


def load_reviews():
    return pd.read_csv(RAW / "google_maps_reviews.csv")
