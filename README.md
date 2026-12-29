# Who Can Actually Afford College?

```
college-affordability/
├── data/
│   ├── raw/                 original datasets (never edited)
│   └── processed/           cleaned table
├── src/
│   ├── config.py            paths and settings
│   ├── load_data.py         read each dataset
│   ├── check_nulls.py       1. null report
│   ├── clean.py             2. clean and fill categories
│   ├── eda.py               3. summaries and figures
│   ├── features.py          model table, split, imputation and encoding
│   ├── torch_model.py       PyTorch network
│   ├── train_models.py      4. baseline, linear, logistic, XGBoost, PyTorch
│   └── evaluate.py          5. test metrics, fairness, worst errors
├── outputs/
│   ├── figures/             charts
│   ├── results/             metrics and saved models
│   └── tableau/             CSVs to connect in Tableau
├── main.py                  runs every step
└── requirements.txt
```

## Run in VS Code
Open the `college-affordability` folder, then in the terminal:

```
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Run one step with `python -m src.clean` (or `src.eda`, `src.evaluate`, ...).
To view datasets as tables, install the recommended Data Wrangler extension, then right-click a file and choose
"Open in Data Wrangler". This works for `.csv` and `.xlsx`.

## Models
- `net_price`: yearly net price for families earning up to $30k (regression).
- `high_burden`: needs more than 20 total work hours a week (classification).
- Inputs: sector, state, degree level, size, locale, Carnegie class, coordinates, minority-serving flags. No cost columns.
- 80/20 split grouped by institution name; XGBoost tuned with cross-validation on the training set only.

## Notes
- Records are institutions, not students, and are not weighted by enrollment.
- Health risk and reviews data are only null-checked; they are not part of this story.
- The reviews file holds reviewer names, so it is excluded from git.
