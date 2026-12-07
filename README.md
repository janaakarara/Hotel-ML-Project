# Task A: Regression (predict ADR)

This folder predicts the **ADR** (average daily rate: the price per night) of a City Hotel (H2) booking at the
moment the booking is made. It compares three models (Linear Regression, Random Forest, and XGBoost), each in a baseline version (default settings) and a
tuned version (grid search). Each model has its own file and is trained
by its own command. The full write-up, with the leakage audit, is in [REPORT.md](REPORT.md) (also as `REPORT.pdf`).

- GitHub repository: https://github.com/janaakarara/Hotel-ML-Project
- Submitted commit SHA: *(fill in when the ZIP is made: `git rev-parse HEAD`)*

## How to run

Tested with Python 3.14.4 on Windows. Run every command from this folder. Set up once:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

| Command | What it does |
|---|---|
| `python main.py analyze` | Data analysis: data quality, summary statistics, leakage evidence and plots |
| `python main.py train linear_regression` | Trains and saves the baseline and tuned Linear Regression (about 25 seconds) |
| `python main.py train random_forest` | Trains and saves the baseline and tuned Random Forest (about 8 minutes) |
| `python main.py train xgboost` | Trains and saves the baseline and tuned XGBoost (about 10 minutes) |
| `python main.py compare` | Compares the trained models, picks the best one and draws which inputs matter (train the models first) |
| `python main.py group` | Trained models on folds that keep similar bookings together (train the models first) |
| `python main.py pca` | Tuned models with and without PCA (train the models first) |
| `python main.py predict 5` | Predicts the ADR of booking number 5 of the test set, next to its real ADR |
| `python main.py predict file.csv` | Predicts every booking in a CSV file with H2.csv's columns |
| `python -m unittest` | Checks the data, the features, the preprocessing and the saved model |

`predict` loads the selected tuned model from `artifacts/`; it never trains. To make every table, figure and
model from zero, run the commands above from `analyze` to `pca`, in that order.

## Results

All CV scores are 5-fold cross-validation on the training set (41,833 bookings). MAE is the average error in
money per night, so lower is better.

| Model | Baseline CV MAE | Tuned CV MAE | Best settings |
|---|---|---|---|
| Linear Regression | 13.538 | 13.542 | Ridge, alpha 0.01 |
| **Random Forest (selected)** | 8.335 | **8.293** | 300 trees, no depth limit, min_samples_leaf 1 |
| XGBoost | 9.485 | 8.325 | 300 trees, max_depth 8, learning_rate 0.1, subsample 0.8, colsample_bytree 0.8, min_child_weight 1 |

Test set (10,454 bookings, used once per model; the scores are only reported):

| Model | Version | MAE | RMSE | R² |
|---|---|---|---|---|
| Linear Regression | baseline | 13.379 | 19.828 | 0.747 |
| Linear Regression | tuned | 13.382 | 19.829 | 0.747 |
| Random Forest | baseline | 7.814 | 14.457 | 0.865 |
| **Random Forest** | **tuned (selected)** | **7.802** | **14.446** | **0.866** |
| XGBoost | baseline | 9.248 | 14.874 | 0.857 |
| XGBoost | tuned | 8.011 | 13.682 | 0.879 |

`outputs/<model>_results.csv` also has the spread of the CV MAE over the 5 folds (`cv_MAE_std`) and the error on the rows the
model learned from (`train_MAE`). With similar bookings kept in the same fold (`outputs/group_check.csv`), the order of the models is
the same: Random Forest 9.754, Linear Regression 13.684 (tuned, CV MAE).

Selection rule: the tuned model with the lowest cross-validated MAE. The test set never chooses anything.

Search space (`GridSearchCV`, every combination, 5-fold CV on the training set; it picks the lowest CV MAE and
also records RMSE and R²). Each one is the `GRID` in the model's file in `src/regression/`. Every combination and
its scores are in `outputs/<model>_search.csv`.

| Model | Settings tried | Combinations |
|---|---|---|
| Linear Regression | Ridge, alpha 0.01, 0.1, 1, 10, 100 | 5 |
| Random Forest | n_estimators 100, 300 × max_depth 20, None × min_samples_leaf 1, 3 | 8 |
| XGBoost | n_estimators 100, 300 × learning_rate 0.05, 0.1 × max_depth 6, 8 × subsample 0.8, 1.0 × colsample_bytree 0.8 × min_child_weight 1, 3 | 32 |

The `seconds` column of `outputs/<model>_results.csv` is the training time: the 5-fold CV for the baseline,
the whole grid search for the tuned version.

PCA (`outputs/pca_comparison.csv`, `outputs/pca_explained_variance.png`): the tuned settings again, with PCA
between the preprocessing and the model, the same 5-fold CV. 32 of the 159 prepared columns keep 95% of the
variance. PCA makes both models worse, so the selected model uses the original columns.

| Model | Columns | CV MAE | CV RMSE | CV R² |
|---|---|---|---|---|
| Linear Regression | original (159) | 13.542 | 20.045 | 0.743 |
| Linear Regression | PCA (32) | 17.001 | 24.739 | 0.609 |
| Random Forest | original (159) | 8.293 | 15.115 | 0.854 |
| Random Forest | PCA (32) | 12.413 | 19.727 | 0.751 |

## The files

The layout follows Section 15 of the project description. Classification and clustering are made by the other
pairs of the team, so their folders are not here.

```
├── README.md
├── REPORT.md, REPORT.pdf    the report: data, preprocessing, experiments, tuning, PCA, leakage audit, selection
├── requirements.txt         the libraries, with their versions
├── config.yaml              shared settings: seed, data file, test share, CV folds, rare-category share, PCA variance
├── main.py                  the commands above
├── data/H2.csv              the City Hotel bookings
├── src/
│   ├── config.py            reads config.yaml; the project folders; saves figures
│   ├── data/                dataset.py (load and check H2.csv, clean, split), analysis.py (the data analysis)
│   ├── features/            engineering.py (the input columns and the 13 extra features)
│   ├── preprocessing/       pipeline.py (fill gaps, scale, one 0/1 column per category, then the model)
│   ├── regression/          one file per model, each with its model and grid: linear_regression.py,
│   │                        random_forest.py, xgboost.py, xgboost_stacking.py (extra)
│   ├── tuning/              train.py (baseline CV, grid search, test score, saving)
│   ├── evaluation/          compare.py (comparison, selection, feature importance), group_check.py, pca.py (PCA experiment)
│   └── inference/           predict.py (predictions from the saved selected model)
├── artifacts/               the trained pipelines (made by train and pca); not submitted
├── outputs/                 tables and figures: eda_*, <model>_results.csv, <model>_search.csv,
│                            comparison.csv, group_check.csv, pca_comparison.csv, and the .png figures
└── tests/                   test_regression.py (python -m unittest)
```

## How it works

1. **Clean** (`src/data/dataset.py`, `load`): remove padding spaces, exact duplicate rows, bookings with 0
   guests, more than 2 babies, ADR above 1000 and stays longer than 24 nights. 53,239 bookings are left.
2. **Split** (`src/data/dataset.py`, `split`): 80% training, 20% test, with the same share of cancellations in
   both parts (the same split as the classification models). Free stays (ADR 0) are then left out.
3. **Pipeline** (`src/preprocessing/pipeline.py`): the 13 extra features (stay length, party size, log of the
   lead time, the arrival date as sin/cos waves, months since July 2015) -> empty numbers filled with the median, then scaled; empty text
   filled with "Unknown", then one 0/1 column per category -> the model. Everything that learns from data is
   fitted on the training rows only, also inside every cross-validation fold.
4. **Leakage:** these columns are only known after the booking is made, so no model uses them:
   ReservationStatus, ReservationStatusDate, IsCanceled, AssignedRoomType, BookingChanges, DaysInWaitingList,
   RequiredCarParkingSpaces, TotalOfSpecialRequests. A test checks that none of them is an input.
5. **Models** (`src/regression/`): only Linear Regression learns log(1 + ADR); its tuned version is Ridge. All
   random parts use the seed 42 from `config.yaml`, so every run gives the same numbers.

## Extras

### XGBoost Stacking (`src/regression/xgboost_stacking.py`)

An optional ensemble experiment kept separate from the three core models. It stacks three diverse XGBoost base learners using `StackingRegressor(cv=3)`:

- `xgb_mse`: 300 trees, `max_depth=8`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`
- `xgb_mae`: 300 trees, `max_depth=8`, `learning_rate=0.08`, `objective="reg:absoluteerror"`, `subsample=0.8`, `colsample_bytree=0.8`
- `xgb_deep_reg`: 300 trees, `max_depth=10`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.7`, `min_child_weight=5`, `reg_alpha=1.0`, `reg_lambda=2.0`

Run it with:

```powershell
python main.py train xgboost_stacking
```

Tuning (`GridSearchCV`, 5-fold CV on the training set) compares 3 meta-learners: `Ridge(alpha=1.0)`, `Ridge(alpha=100.0)`, and `HuberRegressor(max_iter=500)`:

| Version | Meta-learner | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² | Seconds |
|---|---|---|---|---|---|---|---|---|
| baseline | Ridge (`alpha=1.0`) | 8.176 | **14.064** | **0.874** | 7.854 | **13.495** | **0.883** | 240.8 |
| **tuned** | **`HuberRegressor` (`max_iter=500`)** | **8.169** | 14.087 | 0.873 | **7.852** | 13.541 | 0.882 | 1269.9 |

`HuberRegressor` achieves the lowest CV MAE (**8.169**) across all models in the repository because its loss limits the impact of large residual outliers when blending the three XGBoost predictions.
