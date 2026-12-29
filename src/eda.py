import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES, LOW_INCOME_CEILING, PROCESSED, TABLEAU


def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=200)
    plt.close()


def run():
    df = pd.read_csv(PROCESSED / "institutions_clean.csv")
    low = df[df.income_ceiling == LOW_INCOME_CEILING]

    by_income = df.groupby("income_ceiling").agg(
        records=("gap", "count"), median_net_price=("net_price", "median"), median_gap=("gap", "median"),
        share_with_gap=("gap", lambda s: (s.dropna() > 0).mean()))
    by_sector = low.groupby("sector").agg(
        records=("gap", "count"), median_gap=("gap", "median"),
        hours=("weekly_hours", "median"), parent_hours=("parent_weekly_hours", "median"))
    # total work week = 10 assumed hours + extra hours needed
    by_sector[["hours", "parent_hours"]] += 10
    by_state = (low[low.sector == "Public, 4-year or above"].groupby("state")
                .agg(records=("gap", "count"), median_gap=("gap", "median"))
                .query("records >= 5").sort_values("median_gap"))
    over40 = pd.DataFrame({"group": ["No child care", "Center-based child care"],
                           "share_needing_over_40_hours": [
                               (low[c].dropna() + 10 > 40).mean() for c in ("weekly_hours", "parent_weekly_hours")]})

    for name, table in [("by_income", by_income), ("by_sector", by_sector), ("by_state", by_state)]:
        table.to_csv(TABLEAU / f"{name}.csv")
        print(f"\n{name}\n{table.round(2).head(10).to_string()}")
    over40.to_csv(TABLEAU / "student_parents.csv", index=False)
    print(f"\n{over40.round(3).to_string(index=False)}")

    by_sector[["hours", "parent_hours"]].sort_values("hours").plot.barh(figsize=(10, 5))
    plt.axvline(40, color="black", linestyle="--")
    plt.xlabel("Median total weekly work hours (families up to $30k)")
    plt.ylabel("")
    save("hours_by_sector.png")

    plt.figure(figsize=(8, 5))
    sns.boxplot(low, x="gap", y="region", showfliers=False)
    plt.xlabel("Yearly affordability gap ($)")
    save("gap_by_region.png")

    plt.figure(figsize=(8, 7))
    sns.heatmap(low[["net_price", "gap", "parent_gap", "latitude", "longitude", "hbcu", "hsi"]].corr("spearman"),
                annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1)
    save("correlations.png")


if __name__ == "__main__":
    run()
