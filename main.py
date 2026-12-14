"""The app. Run every command from this folder:

    python main.py analyze                     data analysis: tables and figures in outputs/
    python main.py train linear_regression     train one model, baseline and tuned (also random_forest, xgboost, xgboost_tuned, xgboost_two_stage, xgboost_stacking, neural_network, neural_network_embeddings)
    python main.py compare                     compare the trained models and pick the best one (not the stacking extra)
    python main.py group                       the models on folds that keep similar bookings together (after training)
    python main.py pca                         all models with and without PCA (after training)
    python main.py predict 5                   predict the ADR of booking number 5 of the test set
    python main.py predict file.csv            predict every booking in a CSV file with H2.csv's columns
"""
import sys

from src.config import ART, OUT
from src.data.analysis import analyze
from src.evaluation.compare import compare
from src.evaluation.group_check import group
from src.evaluation.pca import pca
from src.inference.predict import predict
from src.regression import (linear_regression, neural_network, neural_network_embeddings,
                            random_forest, xgboost, xgboost_stacking, xgboost_tuned, xgboost_two_stage)
from src.tuning.train import train

MODELS = {
    "linear_regression": linear_regression,
    "random_forest": random_forest,
    "xgboost": xgboost,
    "xgboost_tuned": xgboost_tuned,
    "xgboost_two_stage": xgboost_two_stage,
    "xgboost_stacking": xgboost_stacking,
    "neural_network": neural_network,
    "neural_network_embeddings": neural_network_embeddings,
}


def trained_models():
    """Models that already have both saved results and tuned artifacts."""
    return [name for name in MODELS if (OUT / f"{name}_results.csv").exists() and (ART / f"{name}_tuned.joblib").exists()]


if __name__ == "__main__":
    command, *args = sys.argv[1:] or ["help"]
    if command == "analyze":
        analyze()
    elif command == "train" and len(args) == 1 and args[0] in MODELS:
        model_file = MODELS[args[0]]  # only this model is trained
        if hasattr(model_file, "run"):  # models with a custom search (Optuna / randomized / embeddings)
            model_file.run()
        else:
            train(args[0], model_file.MODEL, model_file.GRID)
    elif command == "compare":
        # the stacking extra is only an experiment, never a candidate for the selected model
        compare([name for name in trained_models() or list(MODELS) if name != "xgboost_stacking"])
    elif command == "group":
        group(trained_models() or list(MODELS))
    elif command == "pca":
        pca(trained_models() or list(MODELS))
    elif command == "predict" and len(args) == 1:
        predict(args[0])
    else:
        print(__doc__)
