import pandas as pd
from sklearn.model_selection import train_test_split
from config.config import DATA_RAW_PATH, TARGET_CLS, TARGET_REG, TEST_SIZE, RANDOM_STATE, DROP_COLS

def load_data():
    df = pd.read_csv(DATA_RAW_PATH)
    return df


def split_data(df):
    X = df.drop([TARGET_CLS, TARGET_REG, DROP_COLS], axis=1)
    y_cls = df[TARGET_CLS]
    y_reg = df[TARGET_REG]

    return train_test_split(
        X, y_cls, y_reg,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )