import joblib
import pandas as pd
from sklearn.metrics import (brier_score_loss, f1_score, mean_absolute_error, precision_score,
                             r2_score, recall_score, roc_auc_score, root_mean_squared_error)

from src.config import RESULTS, TABLEAU
from src.features import model_table, split


def regression_metrics(y, p):
    return {"RMSE": root_mean_squared_error(y, p), "MAE": mean_absolute_error(y, p), "R2": r2_score(y, p)}


def classification_metrics(y, p):
    hat = (p >= 0.5).astype(int)
    return {"AUC": roc_auc_score(y, p) if y.nunique() > 1 else float("nan"),
            "macro_F1": f1_score(y, hat, average="macro"),
            "precision": precision_score(y, hat, zero_division=0),
            "recall": recall_score(y, hat, zero_division=0),
            "Brier": brier_score_loss(y, p)}


def run():
    models = joblib.load(RESULTS / "models.joblib")
    _, test = split(model_table())
    test = test.copy()

    for task, metrics in [("net_price", regression_metrics), ("high_burden", classification_metrics)]:
        table = pd.DataFrame({name: metrics(test[task], m.predict(test)) for name, m in models[task].items()}).T
        table.to_csv(RESULTS / f"{task}_results.csv")
        print(f"\n{task}\n{table.round(3).to_string()}")

    test["pred_price"] = models["net_price"]["XGBoost"].predict(test)
    test["p_burden"] = models["high_burden"]["XGBoost"].predict(test)
    test["error"] = test.pred_price - test.net_price
    test["hbcu_group"] = test.hbcu.map({1: "HBCU", 0: "Not HBCU"}).fillna("Unknown")

    groups = []
    for column in ["sector", "region", "hbcu_group"]:
        for value, d in test.groupby(column):
            groups.append({"group": column, "value": value, "n": len(d), "mean_error": d.error.mean(),
                           **regression_metrics(d.net_price, d.pred_price),
                           **classification_metrics(d.high_burden, d.p_burden)})
    groups = pd.DataFrame(groups)
    groups.to_csv(RESULTS / "fairness_by_group.csv", index=False)
    print(f"\n{groups.round(3).to_string(index=False)}")

    worst = test.loc[test.error.abs().nlargest(10).index,
                     ["institution", "state", "sector", "net_price", "pred_price"]]
    worst.to_csv(RESULTS / "worst_errors.csv", index=False)
    print(f"\nworst errors\n{worst.round(0).to_string(index=False)}")
    test.to_csv(TABLEAU / "test_predictions.csv", index=False)


if __name__ == "__main__":
    run()
