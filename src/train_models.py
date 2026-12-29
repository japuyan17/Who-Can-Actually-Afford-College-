import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, XGBRegressor

from src.config import FEATURES, RESULTS, SEED
from src.features import model_table, preprocessor, split
from src.torch_model import TorchNet


class SectorBaseline:
    """Regression: sector median. Classification: sector share of high burden."""

    def __init__(self, classify):
        self.stat = "mean" if classify else "median"

    def fit(self, train, target):
        self.values = train.groupby("sector")[target].agg(self.stat)
        self.default = train[target].agg(self.stat)
        return self

    def predict(self, df):
        return df.sector.map(self.values).fillna(self.default).to_numpy()


class Sklearn:
    def __init__(self, estimator, classify, grid=None):
        self.classify = classify
        self.model = Pipeline([("prep", preprocessor()), ("model", estimator)])
        self.grid = grid

    def fit(self, train, target):
        if self.grid:
            search = GridSearchCV(self.model, self.grid, cv=GroupKFold(5),
                                  scoring="roc_auc" if self.classify else "neg_root_mean_squared_error")
            search.fit(train[FEATURES], train[target], groups=train.institution)
            print(f"best XGBoost params ({target}): {search.best_params_}")
            self.model = search.best_estimator_
        else:
            self.model.fit(train[FEATURES], train[target])
        return self

    def predict(self, df):
        if self.classify:
            return self.model.predict_proba(df[FEATURES])[:, 1]
        return self.model.predict(df[FEATURES])


def build(classify):
    grid = {"model__max_depth": [3, 5], "model__n_estimators": [300, 600], "model__learning_rate": [0.03, 0.1]}
    linear = LogisticRegression(max_iter=5000) if classify else Ridge(alpha=1.0)
    xgb = (XGBClassifier if classify else XGBRegressor)(random_state=SEED, subsample=0.8)
    return {"Sector baseline": SectorBaseline(classify),
            "Logistic regression" if classify else "Linear (ridge) regression": Sklearn(linear, classify),
            "XGBoost": Sklearn(xgb, classify, grid),
            "PyTorch MLP": TorchNet(classify)}


def run():
    np.random.seed(SEED)
    train, test = split(model_table())
    print(f"train {len(train)}, test {len(test)}")
    models = {task: {name: m.fit(train, target) for name, m in build(classify).items()}
              for task, target, classify in [("net_price", "net_price", False),
                                             ("high_burden", "high_burden", True)]}
    joblib.dump(models, RESULTS / "models.joblib")


if __name__ == "__main__":
    # import through the package so the saved classes can be reloaded
    from src.train_models import run as main
    main()
