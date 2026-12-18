# Task A – Regression Report: Predicting ADR (City Hotel, H2)

Every number below comes from the files in `outputs/`, made by the commands in Section 11 (seed 42; every run
gives the same numbers).

## 1. Task and prediction point

- **Target:** `ADR` (Average Daily Rate), the average price per night of a booking.
- **Prediction point:** the moment the booking is entered in the hotel system. At that moment the hotel knows
  who is booking, for which dates, how many guests, which room type, meal, deposit and booking channel. It does
  not yet know whether the booking will be canceled, which room will really be given, or what the guest will
  change or request before arrival.
- **Use:** quote the expected price of a new booking. Only columns known at the prediction point are inputs
  (Section 6).

## 2. Data

- **File:** `data/H2.csv` (City Hotel) from the mirror given in the project description. `read()` in `src/data/dataset.py` checks it
  has 79,330 rows and 31 columns. H1 (Resort Hotel) is not used, and nothing is merged.
- **Column names:** the original source labels, unchanged. The code adds 13 new columns with new names
  (Section 5.2). Two source columns are changed in place and keep their name: `Children` (empty → 0) and `Agent`
  (an ID number turned into text, "NULL" → "-1").

### 2.1 Data understanding (`python main.py analyze`)

Raw file checks (`outputs/eda_quality.csv`, `outputs/eda_summary.csv`):

| Check | Result |
|---|---|
| Size | 79,330 rows × 31 columns |
| Exact duplicate rows | 25,902 |
| Bookings with 0 guests | 167 |
| Bookings with more than 2 babies (9 and 10) | 2 |
| ADR above 1000 (one booking at 5,400; the next highest is 510) | 1 |
| Stays longer than 24 nights | 39 |
| Empty cells | Children 4, Country 24 |
| The word "NULL" (no agent / no company) | Agent 8,131, Company 75,641 |
| Text values padded with spaces (`"HB       "`) | Meal, Country, ReservedRoomType, AssignedRoomType, DepositType, Agent, Company |
| Country written "CN" instead of China's code "CHN" | yes |

- **Types:** 18 number columns and 13 text columns (`eda_summary.csv`, column `type`). `Agent` and `Company` look
  like numbers but are ID codes, so they are treated as categories, not amounts.
- **Category cardinality** (different values, clean data): Agent 224, Company 203, Country 165, MarketSegment 8,
  ReservedRoomType 7, DistributionChannel 5, Meal 4, CustomerType 4, DepositType 3.
- **Ranges and skew** (clean data): ADR from 0 to 510, median 105.3, skew 0.68 (a mild right tail). Strongly
  skewed inputs: PreviousCancellations (skew 22.89), PreviousBookingsNotCanceled (19.32), Babies (12.37),
  IsRepeatedGuest (5.40), LeadTime (1.58, from 0 to 629 days).
- **Figures:** `outputs/eda_histograms.png` (every number column) and `outputs/eda_adr.png` (ADR before cleaning
  with the 5,400 outlier, mean ADR by arrival month, mean ADR by reserved room type). ADR is highest in summer
  and differs a lot between room types, so the arrival date and `ReservedRoomType` are expected to matter most.

![Histograms](outputs/eda_histograms.png)

![ADR](outputs/eda_adr.png)

### 2.2 Cleaning (`load` in `src/data/dataset.py`)

Fixed rules that learn nothing from the data, so they are safe before the split:

1. Remove the padding spaces of text values and change Country "CN" to "CHN".
2. Remove exact duplicate rows. There is no booking ID, so an identical copy could otherwise sit in both the
   training and the test rows and make the test score too optimistic.
3. Remove bookings with 0 guests, more than 2 babies (typing mistakes), ADR above 1000 (one value of 5,400) and
   stays longer than 24 nights (rare extreme stays).

**53,239 bookings are left.**

## 3. Split and validation protocol (`split` in `src/data/dataset.py`)

- One fixed 80/20 split with seed 42: **42,591 training and 10,648 test bookings**. It is stratified on
  `IsCanceled` (30.1% cancellations in both parts), so it is the same split the classification task uses.
  `IsCanceled` only decides which part a row goes to; no regression model sees it.
- Free stays (ADR 0) are then removed from both parts: 758 training and 194 test bookings. About half of them
  (469 of 952) are in the Complementary market segment; the rest are free stays in other segments. A price of 0
  is a decision about the guest, not a price the booking's details explain, so the task is defined as predicting
  the price of **paid** bookings. **Left: 41,833 training and 10,454 test bookings.**
- **Model choice and tuning:** 5-fold cross-validation (CV) on the training rows only. The folds are not shuffled,
  so every model and every setting is scored on exactly the same 5 folds (a fair comparison).
- **Test set:** used once per model (the baseline and the tuned version of each), only to report how it does. It never chooses anything.
  One later check (Section 8.2) uses it again, only to explain these scores.

## 4. Metrics

- **MAE** (mean absolute error): the average error in money per night. It is the selection metric because it
  is easy to explain and is not driven by a few very large errors.
- **MSE / RMSE** (root of the mean squared error): punishes large errors more.
- **± (std of the 5 folds)**: how much the CV MAE changes from fold to fold (`cv_MAE_std`). A small value means a stable score.
- **Train MAE**: the error on the rows the model learned from (average of the 5 rounds). When it is much smaller than the CV MAE,
  the model memorizes its training rows.
- **R²**: the share of the differences in ADR the model explains (1 = perfect, 0 = no better than the mean).
- **Training time** (`seconds`): the 5-fold CV for a baseline, the whole grid search for a tuned model.

## 5. Features and preprocessing (`src/preprocessing/pipeline.py`)

### 5.1 Inputs

22 source columns, all known at the prediction point (justified one by one in Section 6.2):

- Numbers (12): LeadTime, ArrivalDateYear, ArrivalDateWeekNumber, ArrivalDateDayOfMonth, StaysInWeekendNights,
  StaysInWeekNights, Adults, Children, Babies, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled.
- Categories (9): ArrivalDateMonth, Meal, Country, MarketSegment, DistributionChannel, ReservedRoomType,
  DepositType, Agent, CustomerType.
- `Company`: used only to make `HasCompany`.

### 5.2 Derived features (`src/features/engineering.py`)

13 new columns. Each one is a fixed formula on a single row and learns nothing, so it cannot leak information
between rows:

| Feature | Formula | Why |
|---|---|---|
| LogLeadTime | log(1 + LeadTime) | LeadTime is skewed (skew 1.58); the log makes the long tail shorter for the linear model |
| TotalNights | weekend + week nights | stay length in one number |
| WeekendShare | weekend nights / TotalNights | weekend stays are priced differently |
| TotalGuests | Adults + Children + Babies | party size drives room size and price |
| HasChildren | 1 if Children + Babies > 0 | families book different rooms |
| HasCompany | 1 if a company number is given | company bookings often have negotiated prices |
| month_sin, month_cos | sin/cos of 2π·month/12 | the year is a cycle: December sits next to January |
| dow_sin, dow_cos | sin/cos of 2π·weekday/7 | the arrival weekday, as a cycle |
| week_sin, week_cos | sin/cos of 2π·week/53 | the arrival week, as a cycle |
| TimeIndex | days since 1 July 2015 / 30.4375 (months) | prices rise over the two years; one column that keeps growing lets a tree follow that |

### 5.3 Preprocessing

One scikit-learn `Pipeline` for every model: derived features → preprocessing → model. Everything that learns
from data is fitted on the training rows only, and again inside every CV fold.

- **Numbers (25 = 12 source + 13 derived):** empty cells filled with the training median (only `WeekendShare`
  can be empty, for 0-night stays; `Children` is filled with 0 before), then `StandardScaler` (mean 0, spread 1).
  Scaling is needed by Linear Regression (Ridge, Huber) and PCA; it does not change the trees.
- **Categories (9):** empty cells filled with "Unknown" (the 24 empty Country cells), then one 0/1 column per
  category (`OneHotEncoder`). Categories in under 0.1% of the training rows share one "infrequent" column, and a
  category never seen in training goes there too, so a new value cannot crash the prediction.
- **Result:** 159 columns go into every model.
- **Skew:** the trees do not care about skew. For Linear Regression the target is learned on a log scale
  (`log(1 + ADR)`, turned back with `exp(x) − 1`), because prices change by percentages, and LeadTime gets
  `LogLeadTime`.

### 5.4 How two of these choices were made

The rare-category limit (0.1% instead of 0.5%) and `TimeIndex` were chosen with 5-fold CV on the training rows, with the tuned
settings (the default Linear Regression). The test set was not used:

| CV MAE | limit 0.5%, no TimeIndex | + TimeIndex | + limit 0.1% | both (used) |
|---|---|---|---|---|
| Linear Regression | 13.855 | 13.848 | 13.545 | **13.538** |
| Random Forest | 8.533 | 8.370 | 8.450 | **8.293** |

- **Limit 0.1%:** at 0.5%, 10% of the training bookings have their agent hidden in the "infrequent" column; at 0.1% only 2.7%.
  Different agents sell at different prices, so keeping them apart helps every model.
- **TimeIndex:** it helps Random Forest and does nothing for Linear Regression. It describes dates inside the data (July 2015 – August
  2017); a later date would be a value no tree has seen (Section 12).

## 6. Leakage audit (regression)

### 6.1 Columns left out, and why

These 8 source columns are only known after the prediction point, so no model uses them:

| Column | Why it is not known when the booking is made |
|---|---|
| ReservationStatus | the final outcome (Check-Out, Canceled, No-Show) |
| ReservationStatusDate | the date of that final outcome |
| IsCanceled | whether the booking will be canceled, a future event |
| AssignedRoomType | the room really given, decided at check-in |
| BookingChanges | counts changes made until check-in or cancellation |
| DaysInWaitingList | counts days until the booking is confirmed |
| RequiredCarParkingSpaces | can be asked for later, up to arrival |
| TotalOfSpecialRequests | can be added later, up to arrival |

Evidence (`outputs/eda_leakage.csv`): the mean ADR changes when some of these later facts are true, so a model
given them would learn from information it cannot have when quoting a price.

| Condition (clean data) | Mean ADR if true | Mean ADR if false |
|---|---|---|
| RequiredCarParkingSpaces > 0 | 122.5 | 110.8 |
| TotalOfSpecialRequests > 0 | 116.0 | 106.2 |
| BookingChanges > 0 | 110.6 | 111.3 |
| AssignedRoomType differs from ReservedRoomType | 101.3 | 112.4 |
| ReservationStatus is not Check-Out | 117.1 | 108.6 |

### 6.2 Why each input is allowed at the prediction point

| Input | Known when the booking is made because… |
|---|---|
| LeadTime | it is the gap between the booking day and the arrival day, both known when booking |
| ArrivalDateYear, ArrivalDateMonth, ArrivalDateWeekNumber, ArrivalDateDayOfMonth | the guest chooses the arrival date when booking |
| StaysInWeekendNights, StaysInWeekNights | the guest chooses the stay length when booking |
| Adults, Children, Babies | the party size is given when booking |
| IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled | the customer's history before this booking |
| Meal | the meal package is chosen when booking |
| Country | the guest's country is asked when booking (see the risk in 6.3) |
| MarketSegment, DistributionChannel | how the booking was made |
| ReservedRoomType | the room type asked for (not the one finally given) |
| DepositType | the deposit agreed when booking |
| Agent, Company (→ HasCompany) | who made the booking or who pays, given when booking |
| CustomerType | the type of booking (Transient, Contract, Group, Transient-Party) |

### 6.3 Indirect leakage risks, and what was done

1. **Duplicate rows:** 25,902 exact copies. Removed before the split, so the same booking cannot be in both the
   training and the test rows.
2. **Preprocessing learned from test rows:** medians, scaling, category lists and PCA are pipeline steps, fitted
   on the training rows only, and on the 4 training folds inside every CV round.
3. **Tuning on the test set:** GridSearchCV uses only CV on the training rows; the test set is scored once per
   model at the end and chooses nothing.
4. **Rules that use ADR:** the ADR > 1000 rule (one row) and the ADR = 0 rule (free stays) look at the target.
   They are fixed rules, not learned, and they define the task (paid bookings with a real price). The test score
   therefore holds for paid bookings only.
5. **Values that can change after booking:** the source describes the stay columns as nights "booked/stayed",
   and the party size can be amended. If a booking was changed, these columns may show the final values. This
   risk is small (the changes themselves, `BookingChanges`, are left out) and is accepted.
6. **Country:** Portugal (PRT) is more common among canceled bookings (30.4%) than kept ones (22.1%), which
   suggests the country may be completed differently depending on what happens later (for example at check-in).
   Country is kept because the guest's country is normally asked when booking and matters for price; this is a
   remaining risk.
7. **Time:** the split is random, so training and test bookings come from the same period (July 2015 – August
   2017). The test score measures new bookings from that period, not prices in a future year.
8. **Stratifying on IsCanceled:** it only decides which part a row goes to; no model sees the column.
9. **Similar bookings:** bookings with the same agent, arrival date and room type often have close prices. 87% of the test bookings
   share these three values with a training booking. They are not exact copies (those are removed), and a hotel that prices a new
   booking does know its earlier prices for that day and room. The group check (Section 8.3) measures how much they help.
   Among them, 867 test bookings (8.3%) have the same 22 inputs as a training booking, and 639 (6.1%) have the same ADR too. These
   639 differ only in columns the models never see (mostly AssignedRoomType, TotalOfSpecialRequests and ReservationStatusDate),
   so they may be rooms booked together. Without the 867, the test MAE of tuned Random Forest goes from 7.80 to 8.04. The group check
   always keeps training bookings like these in one fold.

### 6.4 How the steps are kept apart

- **Cleaning:** fixed rules, before the split; nothing is learned.
- **Feature engineering:** fixed formulas per row, inside the pipeline; nothing is learned.
- **Preprocessing and PCA:** pipeline steps, fitted on the training part of each CV fold, and on all training rows
  for the saved models; never on test rows.
- **Tuning:** 5-fold CV on the training rows only.
- **Final evaluation:** the test rows, once per model; the scores are only reported.

## 7. Models and hyperparameter optimization

### 7.1 Models

| Model | Baseline (defaults) | Why it was chosen |
|---|---|---|
| Linear Regression | `LinearRegression` on log(1 + ADR) | the required simple baseline: a weighted sum of the inputs |
| Random Forest | `RandomForestRegressor(random_state=42)` | an ensemble of trees: learns non-linear rules and interactions |

Random Forest is an ensemble model, as required. Each model has its own file in `src/regression/`
(`linear_regression.py`, `random_forest.py`) with its baseline model and its search space. `python main.py train <model>`
trains only that model, with the shared `src/tuning/train.py`, so they use the same pipeline, split and CV folds. The third
model of the task (XGBoost) and the extra models (an Optuna-tuned XGBoost, a two-stage XGBoost, two neural networks and a
stacking of XGBoost models) are made by a teammate and added the same way; the README lists their results.

### 7.2 Search space and optimization metric

`GridSearchCV` tries every combination with 5-fold CV on the training rows and picks the lowest CV MAE
(`refit="MAE"`); RMSE and R² are recorded too. Every combination and its scores are in
`outputs/<model>_search.csv`.

| Model | Settings tried | Combinations |
|---|---|---|
| Linear Regression | Ridge (the same line with large weights penalized), alpha 0.01, 0.1, 1, 10, 100; Huber (errors larger than epsilon count less), epsilon 1.1, 1.35, 1.75 | 8 |
| Random Forest | n_estimators 100, 300 × max_depth 20, None × min_samples_leaf 1, 3 | 8 |

### 7.3 Best configurations

| Model | Best settings |
|---|---|
| Linear Regression | Huber, epsilon 1.1 |
| Random Forest | n_estimators 300, max_depth None, min_samples_leaf 1 |

## 8. Results

### 8.1 Baseline vs tuned (5-fold CV on the training rows, `outputs/comparison.csv`)

| Model | Version | CV MAE | ± (std of the 5 folds) | Train MAE | CV RMSE | CV R² | Seconds |
|---|---|---|---|---|---|---|---|
| Linear Regression | baseline | 13.538 | 0.091 | 13.472 | 20.043 | 0.743 | 11.1 |
| Linear Regression | tuned | 13.212 | 0.125 | 13.129 | 20.111 | 0.742 | 3083.4 |
| Random Forest | baseline | 8.335 | 0.089 | 3.205 | 15.159 | 0.853 | 68.7 |
| **Random Forest** | **tuned (best of the two)** | **8.293** | **0.090** | **3.158** | **15.115** | **0.854** | **910.9** |

![Baseline vs tuned](outputs/baseline_vs_tuned.png)

- **Linear Regression:** Ridge gives almost the same score as the plain line (best 13.542, alpha 0.01). With 41,833
  rows and 159 columns the plain line barely overfits (train MAE 13.472), so the penalty has nothing to fix; a strong penalty
  (alpha 100, CV MAE 13.795) makes it worse. Huber helps instead (13.538 → 13.212, better than Ridge in all 5 folds):
  errors larger than epsilon count in proportion, not squared, so a few unusual prices pull the line less. The smallest
  epsilon (1.1) is best on MAE; the largest (1.75) is best on RMSE (19.983), because RMSE punishes exactly the big errors
  that Huber cares less about. A straight line cannot capture how season, room type and party size combine, so its
  error stays the highest.
- **Random Forest:** the defaults (100 trees, no depth limit) are already strong; 300 trees improve MAE by only
  0.042. Depth limits and bigger leaves make it worse: the price patterns are detailed.
- **Stability:** the CV MAE changes little between folds (± 0.09), much less than the difference between
  the two model families.
- **Overfitting:** Linear Regression has almost the same error on its training rows as in CV. Random Forest memorizes
  (3.16 on its training rows against 8.29 in CV). It is still clearly better on bookings it has not seen, which is
  what the CV and test scores measure. The selected model (the teammate's Optuna XGBoost, Section 10) memorizes in
  the same way: 2.11 on its training rows against 7.59 in CV. It is still the best model on bookings it has not seen.

### 8.2 Test set (10,454 bookings, once per model)

| Model | Version | Test MAE | Test MSE | Test RMSE | Test R² |
|---|---|---|---|---|---|
| Linear Regression | baseline | 13.379 | 393.153 | 19.828 | 0.747 |
| Linear Regression | tuned | 13.080 | 397.076 | 19.927 | 0.744 |
| Random Forest | baseline | 7.814 | 209.012 | 14.457 | 0.865 |
| **Random Forest** | **tuned (best of the two)** | **7.802** | **208.677** | **14.446** | **0.866** |

The test scores are close to the CV scores, so the CV choice holds on new bookings. The tuned versions are not chosen by these
scores: the selection uses CV only (Section 10).

**Why are the test scores a little better than the CV scores?** This was checked once, after all choices were made. It changed no
model and no setting, and it is not one of the commands (the Linear Regression row was redone after Huber was added). The 5 models of the CV were also scored on the test set (tuned versions, MAE):

| Model | CV | The 5 CV models on the test set | Final model on the test set | Gap: easier test set | Gap: more training data |
|---|---|---|---|---|---|
| Linear Regression | 13.212 | 13.095 | 13.080 | 0.117 | 0.015 |
| **Random Forest** (best of the two) | 8.293 | 8.134 | 7.802 | 0.159 | 0.332 |

- **More training data:** a CV model learns from 4/5 of the training rows, the final model from all of them. Random Forest gains the most,
  probably because more rows also mean more similar bookings to learn from (Section 6.3, risk 9). Linear Regression gains almost nothing.
- **A slightly easier test set:** the same 5 CV models make smaller errors on the test set than on their own folds. With 5 other 80/20
  splits of all 52,287 bookings, the mean MAE is 7.952 for Random Forest (from 7.832 to 8.093), so
  its 7.802 is a little lucky. Linear Regression is in line with the other splits: 13.188 (from 13.000 to 13.390).
- **Not a sign of leakage:** no booking is in both parts, and no row of one part is an exact copy of a row of the other. The
  preprocessing is fitted on training rows only, also inside every fold, and the tuning uses CV only. If one of these leaked, CV would
  look better than the test, the opposite of what is seen here. Similar bookings help the CV and the test scores alike (85% and 87%
  of the scored bookings have one); the group check (Section 8.3) is the stricter score.

![Random Forest on the test set](outputs/random_forest_test.png)

Random Forest (tuned) on the test set. Left: real against predicted price. Middle: the errors, piled up around 0. Right (residual plot): the error of each booking against its
predicted price. Between 50 and 250 (99% of the predictions) the cloud is centered on 0, so the model is not systematically too high or
too low there. At the two ends it is too low on average: by about 10 below 50 (43 bookings) and by about 7 above 250 (44 bookings).
31 bookings are missed by more than 100.

### 8.3 Group check (`python main.py group`, `src/evaluation/group_check.py`)

- **Question:** do similar bookings on both sides of a fold make the scores too good (Section 6.3, risk 9)?
- **How:** the same models and settings, scored with 5 folds (`GroupKFold`) in which all bookings with the same agent, arrival date and
  room type are in the same fold. Training rows only; the test set is not used (`outputs/group_check.csv`).

| Model | Version | CV MAE, normal folds | CV MAE, grouped folds | ± (std) | RMSE, grouped | R², grouped |
|---|---|---|---|---|---|---|
| Linear Regression | baseline | 13.538 | 13.681 | 0.366 | 20.200 | 0.739 |
| Linear Regression | tuned | 13.212 | 13.381 | 0.374 | 20.259 | 0.737 |
| Random Forest | baseline | 8.335 | 9.799 | 0.060 | 16.674 | 0.822 |
| **Random Forest** | **tuned (best of the two)** | **8.293** | **9.754** | **0.076** | **16.601** | **0.824** |

- Random Forest loses the most (tuned 8.293 → 9.754): it uses the prices of similar bookings. Linear Regression
  hardly changes (13.212 → 13.381).
- **The order of the models is the same** (Random Forest, Linear Regression), so the better of the two does not change.
- **Reading:** the normal scores fit a hotel that already has bookings for that day and room; the grouped scores fit a new combination of
  agent, day and room.

### 8.4 Which inputs matter (`outputs/feature_importance.png`, made by `compare`)

![Feature importance](outputs/feature_importance.png)

The figure also shows the teammate's models. Of the two models here:

- **Random Forest:** the number of guests, the reserved room type, `TimeIndex`, the season (week) and agent 9 matter the most.
- **Linear Regression** (size of the weight × spread of the column): the date columns. `ArrivalDateYear` and `TimeIndex` say nearly the same
  thing, so their large weights mostly cancel each other; they should be read together, not one by one.

## 9. PCA experiment (`python main.py pca`, `src/evaluation/pca.py`)

- **What:** PCA (principal component analysis) replaces the 159 prepared columns with fewer new columns
  (components), each a mix of the originals, keeping as much of the spread (variance) of the data as possible.
- **Where:** a pipeline step between the preprocessing and the model, so it is fitted on the training part of
  each CV fold, like every other step. It works on the prepared numbers (filled, scaled, one-hot encoded).
- **How many components:** the fewest that keep **95% of the variance: 32 of 159** (95.1% kept). The curve in
  `outputs/pca_explained_variance.png` rises steeply up to about 20 components and flattens after 32, so more
  components add little information.
- **Comparison:** the tuned settings of Linear Regression and Random Forest, the same 5 folds, with and without PCA
  (`outputs/pca_comparison.csv`; the test set is not used):

| Model | Columns | CV MAE | CV RMSE | CV R² | Seconds |
|---|---|---|---|---|---|
| Linear Regression | original (159) | 13.212 | 20.111 | 0.742 | 1388.4 |
| Linear Regression | PCA (32) | 16.821 | 24.864 | 0.605 | 25.7 |
| Random Forest | original (159) | 8.293 | 15.115 | 0.854 | 166.7 |
| Random Forest | PCA (32) | 12.413 | 19.727 | 0.751 | 319.4 |

![PCA explained variance](outputs/pca_explained_variance.png)

- **Interpretation:** PCA makes both models clearly worse. Its components keep the directions where the inputs
  vary most, not the ones that matter for price, so the 5% of variance it drops can still hold price information.
  Each component also mixes many columns, so a tree can no longer split on one meaningful input such as the room type.
  Random Forest also became slower (319.4 s vs 166.7 s). **The selected model therefore uses the original
  columns.** The fitted PCA pipelines are saved as `artifacts/linear_regression_pca.joblib` and `artifacts/random_forest_pca.joblib`.

## 10. Model selection and deployment

- **Rule:** the tuned model with the lowest 5-fold CV MAE on the training rows.
- **Best of the two models here: Random Forest (tuned)**, CV MAE 8.293, test MAE 7.802, test RMSE 14.446, test R² 0.866.
  On average its predicted price is about 7.8 off the real price per night (the median ADR is 105.3).
- **Selected for the task: the teammate's Optuna-tuned XGBoost (tuned)**, by the same rule over all trained models
  (`python main.py compare`, `outputs/comparison.csv`): CV MAE 7.588, test MAE 7.087, test RMSE 13.321, test R² 0.886.
  The stacking extra is a candidate too, but scores 8.169.

![Selected model on the test set](outputs/selected_model_test.png)

The selected model (Optuna XGBoost, tuned) on the test set (`outputs/selected_model_test.png`, made by `compare`). Left: real
against predicted price; the points stay close to the red line. Middle: the errors, piled up around 0. Right: the error of each
booking against its predicted price, centered on 0 over the whole range.

- Both model families are reported, baseline and tuned, not only the best one.
- **Saved artifacts** (`artifacts/`, made by `train` and `pca`): each file is a whole fitted pipeline (derived
  features, imputers, scaler, encoder, optional PCA, model), so inference uses exactly the preprocessing fitted
  on the training rows.
- **Inference:** `python main.py predict 5` predicts test booking number 5 and shows its real ADR;
  `python main.py predict file.csv` predicts every booking in a CSV file with H2.csv's columns and saves
  `outputs/predictions.csv`. Both load the selected saved pipeline; nothing is retrained.

## 11. Reproducibility

- Python 3.14.4, the library versions pinned in `requirements.txt`.
- Seed 42 for the split and Random Forest; unshuffled 5-fold CV, so the folds are fixed. The shared
  settings (seed, data file, test share, CV folds, rare-category share, PCA variance) are in `config.yaml`.
- Code layout: Section 15 of the project description (`src/data`, `features`, `preprocessing`, `regression`,
  `tuning`, `evaluation`, `inference`, plus `config.yaml` and `tests/`); the README lists every file.
- `python -m unittest` checks the row counts, that no column known only later is an input, the 13 features,
  the 159 prepared columns and that the saved selected model predicts sensible prices.
- Commands, from this folder:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py analyze
python main.py train linear_regression
python main.py train random_forest
python main.py compare
python main.py group
python main.py pca
python main.py predict 5
python -m unittest
```

- On a 16-core computer, training takes about 16 minutes (Linear Regression, mostly the 3 Huber settings) and 8 minutes
  (Random Forest); the `seconds` columns above come from a slower computer, where it takes up to about 3 times longer;
  `group` and `pca` take about 10 minutes each. The trained models (`artifacts/`) are not in the ZIP;
  these commands make them again.

## 12. Limitations

- The test score holds for paid bookings (ADR > 0) from July 2015 – August 2017; prices in a later year may
  differ (Section 6.3, risks 4 and 7), and `TimeIndex` has no value to compare them with (Section 5.4).
- For a combination of agent, day and room that is new, expect an error closer to the group check (MAE about 9.8 in CV for
  Random Forest) than to the normal score (Section 8.3).
- `Country` and the stay/party-size columns carry a small remaining leakage risk (Section 6.3, risks 5 and 6).
- The grids are small (8 and 8 combinations) to keep training time reasonable; a wider search could improve
  Random Forest a little.
