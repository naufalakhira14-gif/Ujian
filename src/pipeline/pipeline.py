from sklearn.pipeline import Pipeline

def build_pipeline(preprocessor, model):

    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])