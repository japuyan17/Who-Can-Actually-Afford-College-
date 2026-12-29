from src.config import CATEGORICAL, PROCESSED
from src.load_data import load_affordability

COLUMNS = {
    "Unit ID": "unit_id", "Institution Name": "institution", "State Abbreviation": "state",
    "Sector Name": "sector", "Highest Level Offered Name": "highest_level",
    "Institution Size Category Name": "size", "Degree of Localization Name": "locale",
    "2021 Carnegie Classification Name": "carnegie", "Region": "region",
    "Latitude": "latitude", "Longitude": "longitude",
    "HBCU": "hbcu", "HSI": "hsi", "PBI": "pbi", "TRIBAL": "tribal", "AANAPII": "aanapii",
    "Student Family Earnings Ceiling": "income_ceiling", "Net Price": "net_price",
    "Affordability Gap (net price minus income earned working 10 hrs at min wage)": "gap",
    "Weekly Hours to Close Gap": "weekly_hours",
    "Student Parent Affordability Gap: Center-Based Care": "parent_gap",
    "Weekly Hours to Close Gap: Center-Based Care": "parent_weekly_hours",
}


def run():
    df = load_affordability()[list(COLUMNS)].rename(columns=COLUMNS).drop_duplicates()
    # Categories are filled here. Numeric features are imputed inside the model pipeline
    # (fit on training data only). Prices and gaps are outcomes, so they are never imputed.
    df[CATEGORICAL] = df[CATEGORICAL].fillna("Unknown").astype(str)
    df["region"] = df.region.fillna("Other")
    df.to_csv(PROCESSED / "institutions_clean.csv", index=False)
    print(f"saved institutions_clean.csv {df.shape}")


if __name__ == "__main__":
    run()
