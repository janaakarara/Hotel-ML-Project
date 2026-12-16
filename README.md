# Task A: Regression (predict ADR)

This folder predicts the **ADR** (average daily rate: the price per night) of a City Hotel (H2) booking at the
moment the booking is made. It compares three core models (Linear Regression, Random Forest, and XGBoost) and four extra
models (an Optuna-tuned XGBoost, a two-stage XGBoost, and two neural networks), each in a baseline version (default
settings) and a tuned version (a hyperparameter search). Each model has its own file and is trained by its own command. The full write-up, with the leakage audit, is in [REPORT.md](REPORT.md) (also as `REPORT.pdf`).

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
| `python main.py train linear_regression` | Trains and saves the baseline and tuned Linear Regression (about 16 minutes; the 3 Huber settings take most of it) |
| `python main.py train random_forest` | Trains and saves the baseline and tuned Random Forest (about 8 minutes) |
| `python main.py train xgboost` | Trains and saves the baseline and tuned XGBoost (about 10 minutes) |
| `python main.py train xgboost_tuned` | XGBoost tuned with Optuna and early stopping (about 2.3 hours) |
| `python main.py train xgboost_two_stage` | Two-stage XGBoost: price tier first, then the ADR inside the tier (about 15 minutes) |
| `python main.py train neural_network` | Neural network (PyTorch) on the same prepared columns (about 1.6 hours) |
| `python main.py train neural_network_embeddings` | Neural network with embeddings for the text columns (about 15 hours) |
| `python main.py train xgboost_stacking` | The stacking extra: 3 XGBoost models combined (about 25 minutes) |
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
| Linear Regression | 13.538 | 13.212 | Huber, epsilon 1.1 |
| Random Forest | 8.335 | 8.293 | 300 trees, no depth limit, min_samples_leaf 1 |
| XGBoost | 9.485 | 8.325 | 300 trees, max_depth 8, learning_rate 0.1, subsample 0.8, colsample_bytree 0.8, min_child_weight 1 |
| **XGBoost, Optuna (selected)** | 9.485 | **7.588** | learning_rate 0.024, max_depth 12, subsample 0.93, colsample_bytree 0.56, up to 2,000 trees with early stopping |
| XGBoost, two-stage | 8.226 | 8.053 | 3 price tiers, 300 trees per tier, max_depth 8, learning_rate 0.1 |
| Neural network | 9.348 | 8.745 | 3 hidden layers (256, 128, 64), dropout 0.2, SmoothL1 loss on log ADR |
| Neural network, embeddings | 9.523 | 8.777 | embeddings for the text columns, 3 hidden layers (256, 128, 64), dropout 0.2, weight decay 0.001 |
| XGBoost stacking (extra) | 8.176 | 8.169 | the 3 XGBoost models combined by `HuberRegressor` (see Extras) |

The Optuna XGBoost starts from the same default XGBoost, so its baseline is the plain XGBoost baseline.

Test set (10,454 bookings, used once per model; the scores are only reported):

| Model | Version | MAE | RMSE | R² |
|---|---|---|---|---|
| Linear Regression | baseline | 13.379 | 19.828 | 0.747 |
| Linear Regression | tuned | 13.080 | 19.927 | 0.744 |
| Random Forest | baseline | 7.814 | 14.457 | 0.865 |
| Random Forest | tuned | 7.802 | 14.446 | 0.866 |
| XGBoost | baseline | 9.248 | 14.874 | 0.857 |
| XGBoost | tuned | 8.011 | 13.682 | 0.879 |
| **XGBoost, Optuna** | **tuned (selected)** | **7.087** | **13.321** | **0.886** |
| XGBoost, two-stage | baseline | 7.958 | 13.854 | 0.876 |
| XGBoost, two-stage | tuned | 7.762 | 13.737 | 0.878 |
| Neural network | baseline | 8.752 | 15.085 | 0.853 |
| Neural network | tuned | 8.296 | 14.442 | 0.866 |
| Neural network, embeddings | baseline | 9.025 | 15.247 | 0.850 |
| Neural network, embeddings | tuned | 8.219 | 14.439 | 0.866 |

`outputs/<model>_results.csv` also has the spread of the CV MAE over the 5 folds (`cv_MAE_std`) and the error on the rows the
model learned from (`train_MAE`). With similar bookings kept in the same fold (`outputs/group_check.csv`), every
model gets worse, and the Optuna XGBoost is still the best (tuned, CV MAE): XGBoost, Optuna 8.825, XGBoost stacking (extra) 9.009, XGBoost, two-stage 9.014, XGBoost 9.233, Neural network, embeddings 9.617, Neural network 9.652, Random Forest 9.754, Linear Regression 13.381.

Selection rule: the tuned model with the lowest cross-validated MAE. The test set never chooses anything. The
stacking extra is a candidate too, but it is not the best (8.169). The Optuna search scores its settings on shuffled folds; with the grid XGBoost
settings that gives 8.354 against 8.337 on the normal folds, so the comparison stays fair.

Search space (5-fold CV on the training set; the lowest CV MAE wins, RMSE and R² are also recorded). Most models
use `GridSearchCV` (every combination of the `GRID` in the model's file in `src/regression/`). The Optuna XGBoost
uses Optuna (30 trials, TPE sampler, unpromising trials stopped early), and the embedding network uses
`RandomizedSearchCV` (4 random settings out of the 8 combinations below). Every setting tried and its scores are in `outputs/<model>_search.csv`.

| Model | Settings tried | Combinations |
|---|---|---|
| Linear Regression | Ridge, alpha 0.01, 0.1, 1, 10, 100; Huber, epsilon 1.1, 1.35, 1.75 | 8 |
| Random Forest | n_estimators 100, 300 × max_depth 20, None × min_samples_leaf 1, 3 | 8 |
| XGBoost | n_estimators 100, 300 × learning_rate 0.05, 0.1 × max_depth 6, 8 × subsample 0.8, 1.0 × colsample_bytree 0.8 × min_child_weight 1, 3 | 32 |
| XGBoost, Optuna | learning_rate 0.01–0.1, max_depth 6–12, min_child_weight 1–10, subsample 0.6–0.95, colsample_bytree 0.5–0.9, colsample_bylevel 0.7–1, reg_alpha, reg_lambda, gamma, max_bin 128/256/512; trees set by early stopping (up to 2,000) | 30 trials |
| XGBoost, two-stage | learning_rate 0.05, 0.1 × max_depth 6, 8 | 4 |
| Neural network | hidden layers (256, 128) or (256, 128, 64) × dropout 0.1, 0.2 | 4 |
| Neural network, embeddings | hidden layers (256, 128) or (256, 128, 64) × dropout 0.1, 0.2 × weight decay 0.0001, 0.001 | 4 of 8 |

The `seconds` column of `outputs/<model>_results.csv` is the training time: the 5-fold CV for the baseline,
the whole grid search for the tuned version.

PCA (`outputs/pca_comparison.csv`, `outputs/pca_explained_variance.png`): the tuned settings again, with PCA
between the preprocessing and the model, the same 5-fold CV. 32 of the 159 prepared columns keep 95% of the
variance. PCA makes every model worse, so the selected model uses the original columns. Here the Optuna XGBoost is
scored on the normal folds, not on its own shuffled ones, so its original-columns score is 7.528 instead of 7.588.

| Model | Columns | CV MAE | CV RMSE | CV R² |
|---|---|---|---|---|
| Linear Regression | original (159) | 13.212 | 20.111 | 0.742 |
| Linear Regression | PCA (32) | 16.821 | 24.864 | 0.605 |
| Random Forest | original (159) | 8.293 | 15.115 | 0.854 |
| Random Forest | PCA (32) | 12.413 | 19.727 | 0.751 |
| XGBoost | original (159) | 8.325 | 14.218 | 0.871 |
| XGBoost | PCA (32) | 11.434 | 18.234 | 0.788 |
| XGBoost, Optuna | original (159) | 7.528 | 13.889 | 0.877 |
| XGBoost, Optuna | PCA (32) | 11.118 | 18.359 | 0.785 |
| XGBoost, two-stage | original (159) | 8.053 | 14.170 | 0.872 |
| XGBoost, two-stage | PCA (32) | 10.907 | 18.003 | 0.793 |
| XGBoost stacking (extra) | original (159) | 8.169 | 14.087 | 0.873 |
| XGBoost stacking (extra) | PCA (32) | 11.008 | 17.872 | 0.796 |
| Neural network | original (159) | 8.745 | 15.004 | 0.856 |
| Neural network | PCA (32) | 10.014 | 17.031 | 0.815 |
| Neural network, embeddings | original (159) | 8.678 | 15.158 | 0.853 |
| Neural network, embeddings | PCA (32) | 10.086 | 17.203 | 0.811 |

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
│   ├── preprocessing/       pipeline.py (fill gaps, scale, one 0/1 column per category, then the model),
│   │                        embeddings.py (the text columns as numbers for the embedding network)
│   ├── regression/          one file per model, each with its model and grid: linear_regression.py,
│   │                        random_forest.py, xgboost.py, xgboost_tuned.py, xgboost_two_stage.py,
│   │                        neural_network.py, neural_network_embeddings.py, xgboost_stacking.py (extra)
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
5. **Models** (`src/regression/`): only Linear Regression learns log(1 + ADR); its tuned version is Huber. All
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

`HuberRegressor` gives the lower CV MAE (**8.169**), but only 0.008 below the Ridge meta-learner, much less than the spread between folds (about 0.12). `python main.py compare` includes it, but the Optuna XGBoost is better (7.588).
