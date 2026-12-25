from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ARTIFACTS_DIR, RANDOM_STATE, TARGET_CLASSIFICATION, TEST_SIZE, RF_HGB_THRESHOLD
from pipeline.artifacts import dump_model, run_grid_search, save_best_params, save_feature_importance, save_plots, save_results, save_table
from pipeline.data import SCORING, get_cv, load_data, split_data
from pipeline.evaluation import cv_metrics, test_metrics
from pipeline.models.HistBoost import FILE_PREFIX as HGB_FILE_PREFIX
from pipeline.models.HistBoost import OUTPUT_DIR as HGB_OUTPUT_DIR
from pipeline.models.RandomForrestClassifier import OUTPUT_DIR as RF_OUTPUT_DIR
from pipeline.thresholds import choose_threshold, fbeta_scorer

OUTPUT_DIR = ROOT / ARTIFACTS_DIR / "classification" / "rf_hgb_ensemble"
MODEL_NAME = "Ensemble"
FILE_PREFIX = "ensemble"

# "voting" averages the two probabilities (cheap, hard to overfit).
# "stacking" trains a logistic-regression meta-model on out-of-fold
# predictions (higher ceiling, roughly 5x slower).
ENSEMBLE_KIND = "voting"  # base/default kind when no searched winner is passed
# Kinds compared by the ensemble search. Voting and stacking are different
# estimator classes (disjoint params), so each gets its OWN grid search and
# the winners are compared on the same CV folds / refit metric below.
ENSEMBLE_KINDS = ["voting", "stacking"]  # tie-break: earlier kind wins (= voting)
ENSEMBLE_WEIGHTS = [1, 1]  # fallback / base voting estimator; the search picks the winner
# Voting weights for [random_forest, hist_gradient_boosting]: equal, RF-heavy,
# HGB-heavy. Stacking has no voting weights, so it is searched as a single
# fixed candidate (logistic-regression meta-model, see build_ensemble).
ENSEMBLE_WEIGHTS_GRID = [[1, 1], [2, 1], [1, 2]]
# Hyperparameters are selected by F0.5 (F-beta with beta=0.5, precision
# weighted twice recall) at the default 0.5 cut-off -- the same interim
# refit objective as RF/HGB. Local scoring dict only: do NOT add f05 to
# the shared SCORING in pipeline/data.py.
ENSEMBLE_GRID_REFIT_METRIC = "f05"
ENSEMBLE_SCORING = {**SCORING, "f05": fbeta_scorer(beta=0.5)}

# Members are the TUNED RF/HGB pipelines saved as joblibs by their own
# scripts (after their grid searches). Their artifact directories are taken
# from their .py files above (single source of truth: if RF/HGB move their
# OUTPUT_DIR, this follows automatically); filenames are the tuned-joblib
# names their mains save. Run those two scripts first;
# load_member_models() fails fast if a tuned joblib is missing.
RF_JOBLIB_PATH = RF_OUTPUT_DIR / "random_forest_classifier_tuned.joblib"
HGB_JOBLIB_PATH = HGB_OUTPUT_DIR / f"{HGB_FILE_PREFIX}_classifier_tuned.joblib"
RF_REPORT_PARAMS = (
    "class_weight", "max_depth", "max_features", "min_samples_leaf",
    "min_samples_split", "n_estimators", "random_state",
)


def _load_member_joblib(path: Path, label: str, expected_type, run_first: str) -> Pipeline:
    """Load a member's tuned joblib pipeline, failing fast if it is missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"Tuned {label} joblib not found: {path}\n"
            f"Run {run_first} first so it saves {path.name}, "
            f"then re-run ensemble.py."
        )
    model = joblib.load(path)
    classifier = (
        model.named_steps.get("classifier") if isinstance(model, Pipeline) else None
    )
    if not isinstance(classifier, expected_type):
        raise ValueError(
            f"{path} should be a Pipeline ending in {expected_type.__name__}, "
            f"got {type(model).__name__} with classifier {type(classifier).__name__}"
        )
    return model


def load_rf_member() -> Pipeline:
    """Tuned RandomForest pipeline loaded from its joblib."""
    return _load_member_joblib(
        RF_JOBLIB_PATH, "Random Forest", RandomForestClassifier,
        "pipeline/models/RandomForrestClassifier.py",
    )


def load_hgb_member() -> Pipeline:
    """Tuned HistGradientBoosting pipeline loaded from its joblib."""
    return _load_member_joblib(
        HGB_JOBLIB_PATH, "HistGradientBoosting", HistGradientBoostingClassifier,
        "pipeline/models/HistBoost.py",
    )


def load_member_models() -> tuple[Pipeline, Pipeline]:
    """(rf_member, hgb_member) fitted pipelines loaded from the tuned joblibs.

    These are used as member *templates*: sklearn's Voting/Stacking (and
    GridSearchCV/CV) clone estimators before fitting, so each ensemble fit
    refits clones of these tuned pipelines on the relevant training fold.
    The fitted weights inside the joblibs are therefore not frozen -- doing
    so would leak fold data into CV/OOF evaluation.
    """
    return load_rf_member(), load_hgb_member()


def build_rf_pipeline(rf_member: Pipeline | None = None) -> Pipeline:
    """Unfitted clone of the tuned RF joblib pipeline (same preprocessor/params)."""
    if rf_member is None:
        rf_member = load_rf_member()
    return clone(rf_member)


def build_hgb_pipeline(hgb_member: Pipeline | None = None) -> Pipeline:
    """Unfitted clone of the tuned HGB joblib pipeline (same preprocessor/params)."""
    if hgb_member is None:
        hgb_member = load_hgb_member()
    return clone(hgb_member)


def build_ensemble(
    rf_member: Pipeline | None = None,
    hgb_member: Pipeline | None = None,
    ensemble_weights: list | None = None,
    ensemble_kind: str | None = None,
):
    kind = ensemble_kind if ensemble_kind is not None else ENSEMBLE_KIND
    if kind == "stacking" and ensemble_weights is not None:
        raise ValueError(
            "ensemble_weights only apply to voting; stacking has no voting weights"
        )
    members = [
        ("rf", build_rf_pipeline(rf_member)),
        ("hgb", build_hgb_pipeline(hgb_member)),
    ]
    if kind == "voting":
        return VotingClassifier(
            estimators=members,
            voting="soft",
            weights=list(ensemble_weights) if ensemble_weights is not None else list(ENSEMBLE_WEIGHTS),
        )
    if kind == "stacking":
        return StackingClassifier(
            estimators=members,
            final_estimator=LogisticRegression(max_iter=1000),
            stack_method="predict_proba",
            cv=5,
        )
    raise ValueError(f"Unknown ensemble_kind: {kind!r}")


def build_model(
    name: str,
    rf_member: Pipeline | None = None,
    hgb_member: Pipeline | None = None,
    ensemble_weights: list | None = None,
    ensemble_kind: str | None = None,
):
    if name == "random_forest":
        return build_rf_pipeline(rf_member)
    if name == "hist_gradient_boosting":
        return build_hgb_pipeline(hgb_member)
    if name == "ensemble":
        return build_ensemble(rf_member, hgb_member, ensemble_weights, ensemble_kind)
    raise ValueError(f"Unknown model: {name!r}")


def _comparable_score(score) -> float:
    """NaN/None search scores (failed fits) compare as -inf, never as winners."""
    score = float(score) if score is not None else float("nan")
    return float("-inf") if score != score else score  # NaN != NaN


def search_ensemble(
    X_train: pd.DataFrame,
    y_train,
    cv,
    rf_member: Pipeline,
    hgb_member: Pipeline,
    *,
    voting_results_path: Path | None = None,
    stacking_results_path: Path | None = None,
) -> tuple[str, list | None, float, float]:
    """Best-vs-best search: voting over its weights, then vs stacking.

    Voting is searched over its weights ([1,1], [2,1], [1,2]) and stacking
    as a single fixed candidate (logistic-regression meta-model, no weights
    to tune), each with its own grid search on the same CV folds/scoring/
    refit (F0.5, ENSEMBLE_GRID_REFIT_METRIC) -- so the comparison is each method
    at its best, not voting handicapped at equal weights while stacking's
    meta-model has already learned its combination. Ties keep the earlier
    kind in ENSEMBLE_KINDS (voting, the cheaper/simpler one); NaN scores
    from failed fits compare as -inf and can never win. Members are clones
    of the tuned RF/HGB joblib pipelines, refit per fold by the searches.

    Returns (best_kind, best_weights, best_score, total_search_time_s);
    best_weights is None when stacking wins. Raises RuntimeError if every
    search failed (all-NaN scores) instead of silently picking a winner.
    """
    param_grids = {
        "voting": {"weights": ENSEMBLE_WEIGHTS_GRID},
        "stacking": [{}],  # single fixed candidate
    }
    result_paths = {
        "voting": voting_results_path,
        "stacking": stacking_results_path,
    }
    started = time.perf_counter()
    best_kind, best_weights, best_score = None, None, None
    for kind in ENSEMBLE_KINDS:
        print(f"  {kind} grid search ...")
        search = run_grid_search(
            build_ensemble(rf_member, hgb_member, ensemble_kind=kind),
            param_grids[kind],
            X_train, y_train,
            cv=cv, scoring=ENSEMBLE_SCORING, refit=ENSEMBLE_GRID_REFIT_METRIC,
            n_jobs=1, verbose=1,  # the RF member already uses n_jobs=-1
            path=result_paths[kind],
            rank_metric=ENSEMBLE_GRID_REFIT_METRIC, print_best=True,
            extra_columns=("mean_fit_time", "mean_score_time"),
        )
        score = float(search.best_score_)
        weights = (
            list(search.best_params_["weights"]) if kind == "voting" else None
        )
        print(f"  {kind}: best CV {ENSEMBLE_GRID_REFIT_METRIC} = {score:.4f}"
              + (f" | weights = {weights}" if kind == "voting" else ""))
        # Strict > on NaN-safe scores: ties keep the earlier kind, NaN never wins.
        if _comparable_score(score) > _comparable_score(best_score):
            best_kind, best_weights, best_score = kind, weights, score
    if best_kind is None:
        raise RuntimeError(
            "All ensemble searches failed (no valid CV score); "
            "check the member pipelines instead of picking a winner by default."
        )
    return best_kind, best_weights, best_score, time.perf_counter() - started


def _member_classifier_params(model, index: int) -> dict:
    """Classifier params of an ensemble member (fitted estimators_ preferred)."""
    fitted = getattr(model, "estimators_", None)
    estimator = fitted[index] if fitted is not None else model.estimators[index][1]
    return estimator.named_steps["classifier"].get_params()


def serialize_params(
    name: str,
    model,
    ensemble_weights: list | None = None,
    ensemble_kind: str | None = None,
) -> str:
    if name == "random_forest":
        params = model.named_steps["classifier"].get_params()
        params = {key: params[key] for key in RF_REPORT_PARAMS if key in params}
    elif name == "hist_gradient_boosting":
        params = model.named_steps["classifier"].get_params()
    else:
        rf_params = _member_classifier_params(model, 0)
        hgb_params = _member_classifier_params(model, 1)
        # Derive kind from the actual estimator class; an explicit kind that
        # disagrees is a caller bug, not something to record silently.
        derived_kind = None
        if isinstance(model, VotingClassifier):
            derived_kind = "voting"
        elif isinstance(model, StackingClassifier):
            derived_kind = "stacking"
        if (
            ensemble_kind is not None
            and derived_kind is not None
            and ensemble_kind != derived_kind
        ):
            raise ValueError(
                f"ensemble_kind={ensemble_kind!r} does not match fitted "
                f"model ({derived_kind})"
            )
        kind = ensemble_kind if ensemble_kind is not None else (
            derived_kind if derived_kind is not None else ENSEMBLE_KIND
        )
        if ensemble_weights is None and kind == "voting":
            fitted_weights = model.get_params().get("weights")
            ensemble_weights = (
                list(fitted_weights) if fitted_weights is not None else ENSEMBLE_WEIGHTS
            )
        params = {
            "kind": kind,
            "weights": list(ensemble_weights) if kind == "voting" else None,
            "members": ["random_forest", "hist_gradient_boosting"],
            "random_forest": {
                key: rf_params[key] for key in RF_REPORT_PARAMS if key in rf_params
            },
            # categorical_features is a per-dataset mask, not a tuned value.
            "hist_gradient_boosting": {
                key: value
                for key, value in hgb_params.items()
                if key != "categorical_features"
            },
        }
    return json.dumps(params, sort_keys=True, default=str)


def ensemble_config_params(kind: str, weights: list | None) -> dict:
    """Searched ensemble params only (kind + weights), like RF/HGB short_params."""
    return {
        "kind": kind,
        "weights": list(weights) if kind == "voting" and weights is not None else None,
    }


def main() -> None:
    # Fail fast (before any training) if the tuned RF/HGB joblibs are missing.
    rf_member, hgb_member = load_member_models()
    rf_clf_params = rf_member.named_steps["classifier"].get_params()
    hgb_clf_params = hgb_member.named_steps["classifier"].get_params()
    print(f"Loaded RF member  ({RF_JOBLIB_PATH.name}): "
          f"{json.dumps({k: rf_clf_params[k] for k in RF_REPORT_PARAMS if k in rf_clf_params}, sort_keys=True, default=str)}")
    print(f"Loaded HGB member ({HGB_JOBLIB_PATH.name}): "
          f"{json.dumps({k: v for k, v in hgb_clf_params.items() if k != 'categorical_features'}, sort_keys=True, default=str)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    cv = get_cv()
    print(f"Rows: {len(X):,} | features: {X.shape[1]} | cancel rate: {y.mean():.2%}")
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"Ensemble kinds searched: {ENSEMBLE_KINDS}")

    result_rows = []
    threshold_rows = []
    test_results = {}
    fitted_models = {}
    tuned_threshold = 0.5
    baseline_threshold = 0.5
    threshold_mode = "equal"
    tuned_search_time = 0.0
    best_kind = best_weights = best_score = None
    ensemble_search_time = 0.0

    # Order: train baseline (voting [1,1]) first; then, for tuned, grid-search
    # voting weights first and compare the best voting vs stacking (refit F0.5).
    for config in ("baseline", "tuned"):
        if config == "baseline":
            print(f"\n[1/2] {MODEL_NAME} baseline ...")
            kind, weights = "voting", list(ENSEMBLE_WEIGHTS)
        else:
            print(f"\nEnsemble grid searches ({ENSEMBLE_GRID_REFIT_METRIC}) ...")
            best_kind, best_weights, best_score, ensemble_search_time = search_ensemble(
                X_train, y_train, cv, rf_member, hgb_member,
                voting_results_path=OUTPUT_DIR / "ensemble_voting_grid_search_results.csv",
                stacking_results_path=OUTPUT_DIR / "ensemble_stacking_grid_search_results.csv",
            )
            tuned_search_time = ensemble_search_time
            print(f"  Winner: kind = {best_kind} | weights [rf, hgb] = {best_weights} "
                  f"| CV {ENSEMBLE_GRID_REFIT_METRIC} = {best_score:.4f}")
            print(f"\n[2/2] {MODEL_NAME} tuned ...")
            kind, weights = best_kind, best_weights
        model = build_model(
            "ensemble", rf_member, hgb_member, weights, kind
        )
        cv_summary = cv_metrics(model, X_train, y_train, cv)

        threshold_started = time.perf_counter()
        oof_probability = cross_val_predict(
            model,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        if config == "baseline":
            baseline_threshold, oof_precision, oof_recall = choose_threshold(
                y_train, oof_probability,
                mode="equal", target_precision=RF_HGB_THRESHOLD,
            )
        else:
            threshold_mode = "precision_target"
            tuned_threshold, oof_precision, oof_recall = choose_threshold(
                y_train, oof_probability,
                mode=threshold_mode, target_precision=RF_HGB_THRESHOLD,
            )
            tuned_search_time += time.perf_counter() - threshold_started
            print(
                f"  OOF threshold ({threshold_mode}) = {tuned_threshold:.4f} | "
                f"precision = {oof_precision:.4f} | recall = {oof_recall:.4f}"
            )
        threshold = baseline_threshold if config == "baseline" else tuned_threshold
        threshold_rows.append({
            "config": config,
            "threshold": threshold,
            "oof_precision": oof_precision,
            "oof_recall": oof_recall,
        })

        fit_started = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - fit_started
        metrics, prediction, probability = test_metrics(
            model, X_test, y_test, threshold
        )
        params = json.dumps(
            ensemble_config_params(kind, weights), sort_keys=True, default=str
        )
        result_rows.append({
            "task": "classification",
            "model": MODEL_NAME,
            "config": config,
            "params": params,
            "selection_metric": (
                ""
                if config == "baseline"
                else f"grid search ({ENSEMBLE_GRID_REFIT_METRIC}) voting weights vs stacking; {threshold_mode} threshold on OOF predictions"
            ),
            "fit_time_s": fit_time,
            "search_time_s": tuned_search_time if config == "tuned" else 0.0,
            **cv_summary,
            **metrics,
        })
        fitted_models[config] = model
        test_results[config] = {
            "pred": prediction,
            "proba": probability,
        }
        print(
            f"  CV Accuracy = {cv_summary['cv_accuracy_mean']:.4f} | "
            f"test Accuracy = {metrics['test_accuracy']:.4f}"
        )

    save_results(
        result_rows,
        OUTPUT_DIR / f"{FILE_PREFIX}_classification_results.csv",
        merge_key="model", merge_values=MODEL_NAME,
    )
    save_table(threshold_rows, OUTPUT_DIR / "threshold_selection.csv")
    save_best_params(OUTPUT_DIR / f"{FILE_PREFIX}_best_params.json", {
        "best_params": json.loads(result_rows[1]["params"]),
        "decision_threshold": tuned_threshold,
        "baseline_threshold": baseline_threshold,
        "threshold_mode": threshold_mode,
        "target_precision": (
            RF_HGB_THRESHOLD
            if threshold_mode == "precision_target"
            else None
        ),
        "cv_folds": cv.n_splits,
        "test_size": TEST_SIZE,
    })
    save_plots(OUTPUT_DIR, y_test, test_results,
               prefix=FILE_PREFIX, display_name=MODEL_NAME,
               threshold=tuned_threshold, operating_points="tuned",
               threshold_label=threshold_mode, title_suffix="")
    for fi_config in ("baseline", "tuned"):
        save_feature_importance(
            OUTPUT_DIR, fitted_models[fi_config],
            filename_prefix=f"{FILE_PREFIX}_{fi_config}",
            title=f"{MODEL_NAME} {fi_config} permutation importance (top 20)",
            xlabel="Mean drop in PR-AUC", kind="permutation",
            X_test=X_test, y_test=y_test,
        )

    baseline_path = OUTPUT_DIR / f"{FILE_PREFIX}_classifier_baseline.joblib"
    tuned_path = OUTPUT_DIR / f"{FILE_PREFIX}_classifier_tuned.joblib"
    dump_model(fitted_models["baseline"], baseline_path, compress=3)
    dump_model(fitted_models["tuned"], tuned_path, compress=3)

    ensemble_row = result_rows[1]  # tuned row (metrics below describe the tuned model)
    ensemble_metrics = {
        "model": f"{best_kind}_ensemble_rf_hgb",
        "target": TARGET_CLASSIFICATION,
        "random_state": RANDOM_STATE,
        "hyperparameters": json.loads(serialize_params(
            "ensemble", fitted_models["tuned"], best_weights, best_kind,
        )),
        "ensemble_grid_search": {
            "selection": "best voting (over weights grid) vs stacking, same CV folds/refit; ties keep voting",
            "member_joblibs": {
                "random_forest": RF_JOBLIB_PATH.name,
                "hist_gradient_boosting": HGB_JOBLIB_PATH.name,
            },
            "baseline": {"kind": "voting", "weights": list(ENSEMBLE_WEIGHTS)},
            "kinds": ENSEMBLE_KINDS,
            "voting_weights_candidates_rf_hgb": ENSEMBLE_WEIGHTS_GRID,
            "stacking_candidates": "single fixed candidate (logistic regression meta-model)",
            "refit_metric": ENSEMBLE_GRID_REFIT_METRIC,
            "best_kind": best_kind,
            "best_weights_rf_hgb": best_weights,
            "best_score": best_score,
            "search_time_s": ensemble_search_time,
            "results_files": {
                "voting": "ensemble_voting_grid_search_results.csv",
                "stacking": "ensemble_stacking_grid_search_results.csv",
            },
        },
        "test_size": TEST_SIZE,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "decision_threshold": {
            "mode": threshold_mode,
            "target_precision": (
                RF_HGB_THRESHOLD if threshold_mode == "precision_target" else None
            ),
            "value": tuned_threshold,
            "baseline_value": baseline_threshold,
        },
        "test_set_performance": {
            "accuracy": ensemble_row["test_accuracy"],
            "precision": ensemble_row["test_precision"],
            "recall": ensemble_row["test_recall"],
            "f1_score": ensemble_row["test_f1"],
            "roc_auc": ensemble_row["test_roc_auc"],
            "pr_auc": ensemble_row["test_pr_auc"],
            "confusion_matrix": confusion_matrix(
                y_test, test_results["tuned"]["pred"], labels=[0, 1]
            ).tolist(),
        },
        "cross_validation": {
            "folds": cv.n_splits,
            "metrics": {
                metric: {
                    "mean": ensemble_row[f"cv_{metric}_mean"],
                    "std": ensemble_row[f"cv_{metric}_std"],
                }
                for metric in SCORING
            },
        },
    }
    (OUTPUT_DIR / "ensemble_metrics.json").write_text(
        json.dumps(ensemble_metrics, indent=2, default=str),
        encoding="utf-8",
    )

    display_columns = [
        "config",
        "cv_accuracy_mean",
        "cv_f1_mean",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc",
        "test_pr_auc",
        "fit_time_s",
    ]
    print(f"\n=== {MODEL_NAME} results ===")
    print(pd.DataFrame(result_rows)[display_columns].round(4).to_string(index=False))
    print(f"\nSaved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()