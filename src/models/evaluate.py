import mlflow
import mlflow.sklearn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt
import os

import numpy as np

from config.config import *
from src.utils.io import save_model


def evaluate(X_test, y_cls_test, y_reg_test, run_ids):

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    results = {
        "classification": {},
        "regression": {},
        "best_cls": {},
        "best_reg": {}
    }

    best_cls_score = 0
    best_reg_score = float("-inf")

    best_cls_model = None
    best_reg_model = None

    os.makedirs("artifacts", exist_ok=True)

    # =========================
    # CLASSIFICATION
    # =========================
    print("\n=== CLASSIFICATION EVALUATION ===")

    for name, run_id in run_ids["classification"].items():

        model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
        preds = model.predict(X_test)

        acc = accuracy_score(y_cls_test, preds)
        prec = precision_score(y_cls_test, preds, average="weighted")
        rec = recall_score(y_cls_test, preds, average="weighted")

        print(f"{name} | ACC: {acc:.4f}")

        # ======================
        # CONFUSION MATRIX
        # ======================
        cm = confusion_matrix(y_cls_test, preds)

        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot()

        cm_path = f"artifacts/{name}_cm.png"
        plt.savefig(cm_path)
        plt.close()

        # ======================
        # LOG TO MLFLOW
        # ======================
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("precision", prec)
            mlflow.log_metric("recall", rec)
            mlflow.log_artifact(cm_path)

        results["classification"][name] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec
        }

        # BEST MODEL
        if acc > best_cls_score:
            best_cls_score = acc
            best_cls_model = model
            results["best_cls"] = {
                "model": name,
                "accuracy": acc
            }

    # =========================
    # REGRESSION
    # =========================
    print("\n=== REGRESSION EVALUATION ===")

    for name, run_id in run_ids["regression"].items():

        model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
        preds = model.predict(X_test)

        r2 = r2_score(y_reg_test, preds)
        mae = mean_absolute_error(y_reg_test, preds)
        rmse = np.sqrt(mean_squared_error(y_reg_test, preds))

        print(f"{name} | R2: {r2:.4f}")

        plt.figure()
        plt.scatter(y_reg_test, preds)
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.title(f"{name} - Actual vs Predicted")

        plot_path = f"artifacts/{name}_reg_plot.png"
        plt.savefig(plot_path)
        plt.close()

        with mlflow.start_run(run_id=run_id):
            mlflow.log_metric("r2_test", r2)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_artifact(plot_path)

        results["regression"][name] = {
            "r2": r2,
            "mae": mae,
            "rmse": rmse
        }

        if r2 > best_reg_score:
            best_reg_score = r2
            best_reg_model = model
            results["best_reg"] = {
                "model": name,
                "r2": r2
            }

    # =========================
    # SAVE FINAL BEST MODEL
    # =========================
    save_model(best_cls_model, MODEL_DIR / "best_cls.pkl")
    save_model(best_reg_model, MODEL_DIR / "best_reg.pkl")

    print("\n🏆 BEST MODELS SAVED")

    return results