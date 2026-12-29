# Who Can Actually Afford College?
# Who Can Actually Afford College?

An analysis of college affordability for U.S. families earning up to $30,000, built for UC Berkeley's 8th Annual Datathon for Social Good.

## Key findings
- 89% of institution records leave low-income families with an affordability gap (median $9,655 per year).
- With center-based child care, 93% of records require more than 40 work hours a week, compared with 35% without.
- Public 2-year colleges are the most manageable option, at a median of about 13 work hours a week.

## Approach
1. Check and clean the data with pandas.
2. Explore affordability by family income, school type, state and student-parent status.
3. Predict net price and high work burden using a sector baseline, linear and logistic models, XGBoost and PyTorch.
4. Evaluate on held-out institutions, with error analysis by sector, region and HBCU status.

## Results
| Task | Sector baseline | XGBoost |
|---|---|---|
| Net price (RMSE, lower is better) | $6,802 | $6,026 |
| High work burden (AUC, higher is better) | 0.834 | 0.908 |

## Limitations
The data describes institutions rather than individual students and is not weighted by enrollment, so it cannot show who attends college or why.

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
