import pandas as pd
import joblib
import os
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

SCALER_FOLDER = "models/"
os.makedirs(SCALER_FOLDER, exist_ok=True)

SCALERS = {
    "standard": StandardScaler,  # most common
    "minmax": MinMaxScaler,  # keeps values between 0 and 1
    "robust": RobustScaler,  # good when outliers are still in the data
}


def scale_columns(df, columns, method="standard", name="scaler"):
    """
    Fit a scaler on `columns` and return (transformed data and fitted scaler).
    The caller is responsible for storing the scaler so it can be reused at
    """
    data = df.copy()
    scaler = SCALERS[method]()
    data[columns] = scaler.fit_transform(data[columns])
    return data, scaler


def apply_scaler(df, columns, scaler):
    """
    Transform `columns` using already fitted scaler object.
    Use this at predict-time instead of re-fitting every time
    """
    data = df.copy()
    data[columns] = scaler.transform(data[columns])
    return data


def unscale_columns(df, columns, method="standard", name="scaler"):
    """
    Reverse an already applied scaler
    """

    data = df.copy()
    path = f"{SCALER_FOLDER}{name}_{method}.pkl"

    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved scaler at '{path}'. Scale the data first.")

    scaler = joblib.load(path)
    data[columns] = scaler.inverse_transform(data[columns])
    return data
