import mlflow
import mlflow.sklearn

from sklearn.linear_model import LogisticRegression, LinearRegression, ElasticNet
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier

from config.config import *
from src.pipeline.pipeline import build_pipeline
from src.utils.io import save_model


def train_pipeline(preprocessor, X_train, y_cls_train, y_reg_train):

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    run_ids = {
        "classification": {},
        "regression": {}
    }

    best_cls_model = None
    best_reg_model = None

    best_cls_score = 0
    best_reg_score = float("-inf")

    # =========================
    # CLASSIFICATION MODELS
    # =========================
    models_cls = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "DecisionTree": DecisionTreeClassifier(max_depth=5, random_state=42)
    }

    print("\n=== TRAINING CLASSIFICATION ===")

    for name, model in models_cls.items():

        pipe = build_pipeline(preprocessor, model)

        with mlflow.start_run(run_name=f"CLS_{name}") as run:

            pipe.fit(X_train, y_cls_train)

            # ⚠️ NOTE: NO METRIC HERE (biar gak overfit)
            mlflow.log_param("model", name)

            # FIX WARNING
            mlflow.sklearn.log_model(pipe, name="model")

            run_ids["classification"][name] = run.info.run_id

            print(f"[CLS] {name} trained")

            # Simpan sementara (best model nanti dipilih di evaluate)
            best_cls_model = pipe  # sementara (akan overwrite di evaluate)

    # =========================
    # REGRESSION MODELS
    # =========================
    models_reg = {
        "LinearRegression": LinearRegression(),
        "ElasticNet": ElasticNet(),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=200, random_state=42)
    }

    print("\n=== TRAINING REGRESSION ===")

    for name, model in models_reg.items():

        pipe = build_pipeline(preprocessor, model)

        with mlflow.start_run(run_name=f"REG_{name}") as run:

            pipe.fit(X_train, y_reg_train)

            mlflow.log_param("model", name)
            mlflow.sklearn.log_model(pipe, name="model")

            run_ids["regression"][name] = run.info.run_id

            print(f"[REG] {name} trained")

            best_reg_model = pipe  # sementara

    # =========================
    # SAVE DUMMY (AKAN DI-OVERWRITE DI EVALUATE)
    # =========================
    save_model(best_cls_model, MODEL_DIR / "best_cls.pkl")
    save_model(best_reg_model, MODEL_DIR / "best_reg.pkl")

    print("\n💾 Models saved (temporary, final updated after evaluation)")

    return run_ids