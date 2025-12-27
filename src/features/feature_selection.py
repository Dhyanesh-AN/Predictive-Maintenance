from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import numpy as np


def feature_selection(X: pd.DataFrame, y, feature_selector=None):
    print("fs")
    X = X.copy()

    if feature_selector is None:
        fs_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

        fs_model.fit(X, y)

        selector = SelectFromModel(
            fs_model,
            threshold="median",
            prefit=True
        )
    else:
        fs_model, selector = feature_selector

    # IMPORTANT: preserve column names
    support_mask = selector.get_support()
    selected_features = X.columns[support_mask]

    X_selected = X.loc[:, selected_features]

    return X_selected, selected_features, fs_model, selector
