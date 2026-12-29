import pandas as pd

from src.config import RESULTS
from src.load_data import load_affordability, load_health_risk, load_reviews


def null_report(df, name):
    n = df.isna().sum()
    report = pd.DataFrame({"dataset": name, "column": n.index, "nulls": n.values,
                           "pct": (n.values / len(df) * 100).round(1)})
    report = report[report.nulls > 0].sort_values("pct", ascending=False)
    print(f"\n{name}: {df.shape[0]} rows, {df.shape[1]} columns, "
          f"{df.duplicated().sum()} duplicates, {len(report)} columns with nulls")
    if len(report):
        print(report.head(10)[["column", "nulls", "pct"]].to_string(index=False))
    return report


def run():
    reports = [null_report(load(), name) for name, load in [
        ("affordability", load_affordability),
        ("health_risk", load_health_risk),
        ("reviews", load_reviews)]]
    pd.concat(reports).to_csv(RESULTS / "null_report.csv", index=False)


if __name__ == "__main__":
    run()
