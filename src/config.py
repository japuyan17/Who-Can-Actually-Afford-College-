from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
RESULTS = OUTPUTS / "results"
TABLEAU = OUTPUTS / "tableau"
for folder in (PROCESSED, FIGURES, RESULTS, TABLEAU):
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
LOW_INCOME_CEILING = 30000
BURDEN_HOURS = 10  # extra weekly hours on top of the 10 already assumed

CATEGORICAL = ["sector", "state", "highest_level", "size", "locale", "carnegie"]
NUMERIC = ["latitude", "longitude", "hbcu", "hsi", "pbi", "tribal", "aanapii"]
FEATURES = CATEGORICAL + NUMERIC
