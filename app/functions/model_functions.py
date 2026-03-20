import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    AdaBoostClassifier,
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
)
from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    r2_score,
    mean_absolute_error,
    mean_squared_error,
)

MODELS = {
    # ── Classification ──────────────────────────────
    "decision tree": DecisionTreeClassifier,
    "random forest": RandomForestClassifier,
    "gradient boosting": GradientBoostingClassifier,
    "adaboost": AdaBoostClassifier,
    "extra trees": ExtraTreesClassifier,
    "knn": KNeighborsClassifier,
    "svc": SVC,
    "logistic regression": LogisticRegression,
    "naive bayes": GaussianNB,
    # ── Regression ───────────────────────────────────
    "decision tree regressor": DecisionTreeRegressor,
    "random forest regressor": RandomForestRegressor,
    "gradient boosting regressor": GradientBoostingRegressor,
    "adaboost regressor": AdaBoostRegressor,
    "extra trees regressor": ExtraTreesRegressor,
    "knn regressor": KNeighborsRegressor,
    "svr": SVR,
    "linear regression": LinearRegression,
    "ridge": Ridge,
    "lasso": Lasso,
    "elasticnet": ElasticNet,
}
# default parameters unless user overrides it
DEFAULT_PARAMS = {
    # classification
    "decision tree": {},
    "random forest": {},
    "gradient boosting": {},
    "adaboost": {},
    "extra trees": {},
    "knn": {},
    "svc": {"probability": True},
    "logistic regression": {"max_iter": 1000},
    "naive bayes": {},
    # regression
    "decision tree regressor": {},
    "random forest regressor": {},
    "gradient boosting regressor": {},
    "adaboost regressor": {},
    "extra trees regressor": {},
    "knn regressor": {},
    "svr": {},
    "linear regression": {},
    "ridge": {},
    "lasso": {},
    "elasticnet": {},
}


# so evaluate knows which models are which
REGRESSION_MODELS = {
    "decision tree regressor",
    "random forest regressor",
    "gradient boosting regressor",
    "adaboost regressor",
    "extra trees regressor",
    "knn regressor",
    "svr",
    "linear regression",
    "ridge",
    "lasso",
    "elasticnet",
}


def get_available_models():
    # return the names to pick from
    return {
        "classification": {
            "decision tree": "simple and works on any data",
            "random forest": "best all-rounder (even when unsure)",
            "gradient boosting": "highest accuracy but slower to train",
            "adaboost": "boosting ensemble, good on clean data",
            "extra trees": "faster than random forest, low variance",
            "knn": "simple and good for small datasets",
            "svc": "great for small, med, high dimension data",
            "logistic regression": "fast but when relationship is linear",
            "naive bayes": "very fast, good baseline",
        },
        "regression": {
            "decision tree regressor": "simple and handles non-linear data",
            "random forest regressor": "best all-rounder - for continuous numerical values",
            "gradient boosting regressor": "highest accuracy, slower to train for continous numerical values ",
            "knn regressor": "simple, good for small datasets for numerical values",
            "svr": "great for small-medium datasets for numerical values",
            "linear regression": "use when relationship is linear , for numerical values",
            "ridge": "linear + reduces overfitting",
            "lasso": "linear + removes useless features automatically",
        },
    }


def train_model(model_name: str, X_train, y_train, parameters: dict = {}):
    if model_name not in MODELS:
        raise ValueError(
            f"'{model_name}' not found. Choose from: {list(MODELS.keys())}"
        )

    # merge default params with user params — prioritize user params if they overlap
    final_params = {**DEFAULT_PARAMS[model_name], **parameters}

    # build and train
    model = MODELS[model_name](**final_params)
    model.fit(X_train, y_train)
    return model


def predict(model, X):
    # returns predictions as a plain list
    return model.predict(X).tolist()


def predict_proba(model, X):
    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "This model doesn't support probability scores. "
            "Try random forest, gradient boosting, adaboost, extra trees, knn or logistic regression."
        )
    return model.predict_proba(X).tolist()


def evaluate_model(model, X_test, y_test, model_name: str):
    predictions = model.predict(X_test)

    if model_name in REGRESSION_MODELS:  # regression metrics
        return {
            "r2_score": round(r2_score(y_test, predictions), 4),
            "mae": round(mean_absolute_error(y_test, predictions), 4),
            "mse": round(mean_squared_error(y_test, predictions), 4),
        }
    return {
        "accuracy": round(accuracy_score(y_test, predictions), 4),
        "report_per_class": classification_report(
            y_test, predictions, output_dict=True
        ),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }  # classification metrics


# def try_all_models(X_train, y_train, X_test, y_test):

#     results = {}

#     for name in MODELS:
#         try:
#             m = train_model(name, X_train, y_train)
#             preds = m.predict(X_test)
#             if name in REGRESSION_MODELS:
#                 results[name] = round(r2_score(y_test, preds), 4)  # regression → r2
#             else:
#                 results[name] = round(
#                     accuracy_score(y_test, preds), 4
#                 )  # classification → accuracy
#         except Exception as e:
#             results[name] = f"failed — {str(e)}"

#     return dict(
#         sorted(
#             results.items(),
#             key=lambda x: x[1] if isinstance(x[1], float) else -1,
#             reverse=True,
#         )
#     )
