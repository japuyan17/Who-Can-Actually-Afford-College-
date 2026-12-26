# College access, affordability and health by US county

## Run it (VS Code)
1. Install the Python and Jupyter extensions, then open the project folder.
2. In the terminal:
   ```
   python3 -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install pandas numpy scikit-learn xgboost torch matplotlib seaborn openpyxl ipykernel
   ```
3. Put the data in the same folder: the Affordability `.xlsx`, `Health_Risk_Dataset.csv`, the reviews `.csv`,
   and `analytic_data2025*.csv` from
   https://www.countyhealthrankings.org/health-data/methodology-and-sources/data-documentation
4. Open `pipeline.ipynb`, select the `.venv` kernel and Run All. The data center atlas downloads
   automatically. Results land in `outputs/`.

## Tableau (connect to the files in `outputs/`)
| Sheet | File | Build |
|---|---|---|
| Gap by family income | affordability_by_income.csv | `income_ceiling` (discrete) on Columns, `median_weekly_hours` on Rows, bars |
| County map | county_master.csv | Set `fips` to geographic role County; color by `some_college`; tooltip: income, gap, poor_health |
| Income vs college | county_master.csv | `median_income` on Columns, `some_college` on Rows, `fips` on Detail, add trend line |
| Water and health | county_master.csv | `water_violation` on Columns, `AVG(poor_health)` on Rows; filter by income |
| Data centers | county_master.csv | Scatter `dc_count` vs `median_income`, `county` on Detail |
| Model errors | test_predictions.csv | Map `fips`, color by `error` (diverging palette) |

Combine the sheets into a dashboard with `state` as a filter.

## Data decisions and limits
- Gap = net price minus earnings from 10 hours a week at state minimum wage.
- County gap = median across institutions for families earning up to $30k; imputed values are excluded.
- Missing gaps are imputed (median by sector and income band) only in the institution table, and flagged.
- `some_college` is adults aged 25-44 with some post-secondary education, not current enrollment.
- Data center counts are atlas records (buildings, campuses, points), so a campus and its buildings may both count.
- County data cannot show what happens to individual families, and correlation is not causation.
- Health Risk (no location) and Reviews (unrelated businesses) are not joined.
