from src.data.loader import load_data, split_data
from src.features.preprocessing import build_preprocessor
from src.models.train import train_pipeline
from src.models.evaluate import evaluate


def main():

    print("=" * 60)
    print("ML PIPELINE - PLACEMENT DATA")
    print("=" * 60)

    df = load_data()

    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = split_data(df)

    preprocessor = build_preprocessor(X_train)

    run_ids = train_pipeline(
        preprocessor,
        X_train,
        y_cls_train,
        y_reg_train
    )

    results = evaluate(
        X_test,
        y_cls_test,
        y_reg_test,
        run_ids
    )

    print("\n🔥 FINAL RESULT")
    print(results)


if __name__ == "__main__":
    main()