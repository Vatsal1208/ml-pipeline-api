import logging
from fastapi import APIRouter, UploadFile, File
from pydantic import BaseModel
from sklearn.model_selection import train_test_split
import pandas as pd
import json

from fastapi import HTTPException
from functions.cleaning_functions import fill_missing_values, remove_duplicate_rows
from functions.outlier_functions import delete_outlier_rows
from functions.feature_functions import LabelEncode, apply_label_encoding
from functions.scaling_functions import scale_columns, apply_scaler
from functions.model_functions import (
    get_available_models,
    train_model,
    predict,
    predict_proba,
    evaluate_model,
)
from storage import trained_models


logger = logging.getLogger(__name__)
router = APIRouter()

###################################################################
"""
           Preprocessing pipeline
"""
###################################################################


def run_structure(df: pd.DataFrame, target_column: str):
    """
    Clean, remove outliers, encode categorical, and scale numeric columns.

    Returns
    -------
    df: transformed DataFrame(target column untouched)

    summary: dict with counts of what was changed

    encodings: {column_name: mapping_dict} for every label-encoded column

    scaler: fitted sklearn scaler (or None if no numeric cols to scale)

    scaled_cols: list of column names that were scaled
    """
    summary = {}
    encodings = {}

    # 1. Duplicates
    df, removed_count = remove_duplicate_rows(df)
    summary["duplicates_removed"] = removed_count

    # 2. Missing values (numeric only, skip target)
    for col in df.select_dtypes(include="number").columns:
        if col != target_column:
            df = fill_missing_values(df, col, strategy="median")

    # 3. Outliers (numeric only, skip target)
    outliers_removed = {}
    for col in df.select_dtypes(include="number").columns:
        if col != target_column:
            df, removed = delete_outlier_rows(df, col)
            if removed > 0:  # only report columns that had outliers
                outliers_removed[col] = removed

    summary["outliers_removed"] = outliers_removed

    # 4. Label-encode categoricals (skip target)
    # feature_function
    for col in df.select_dtypes(include="object").columns:
        if col != target_column:
            df, mapping = LabelEncode(df, col)
            encodings[col] = mapping

    # 5. Scale numeric features (skip target)
    # scaling_function
    numeric_cols = [
        col
        for col in df.select_dtypes(include="number").columns
        if col != target_column
    ]
    fitted_scaler = None
    if numeric_cols:
        df, fitted_scaler = scale_columns(df, numeric_cols, method="standard")

    summary["rows_remaining"] = len(df)
    return df, summary, encodings, fitted_scaler, numeric_cols


def preprocess_row(
    row: dict, columns: list, encodings: dict, scaler, scaled_cols: list
) -> pd.DataFrame:
    """
    Apply the same transformations used at train-time to a single incoming row.
    columns     : feature columns the model was trained on (in order)
    encodings   : label-encoding mappings from run_structure
    scaler      : fitted scaler object (or None)
    scaled_cols : which columns were scaled
    """
    row_df = pd.DataFrame([row])

    # Encode any categorical columns using the stored mappings
    for col, mapping in encodings.items():
        if col in row_df.columns:
            row_df = apply_label_encoding(row_df, col, mapping)

    # Reorder to match training column order; fill any missing with 0
    row_df = row_df.reindex(columns=columns, fill_value=0)

    # Scale using the fitted scaler (not re-fit — that would be data leakage)
    if scaler is not None and scaled_cols:
        cols_to_scale = [c for c in scaled_cols if c in row_df.columns]
        if cols_to_scale:
            row_df = apply_scaler(row_df, cols_to_scale, scaler)

    return row_df


###################################################################
"""
                        Request shape 
"""
###################################################################


class TrainRequest(BaseModel):
    model_name: str  # which model
    target_column: str  # which column to predict
    model_id: str = "default"  # name to save trained model under
    parameters: dict = {}  # optional parameters; empty = use default


class NewRow(BaseModel):
    data: dict  # row values like {"age": 25, "salary": 50000}
    model_id: str = "default"  # which trained model to use
    return_proba: bool = False  # true = give probability false = give prediction


###################################################################
"""
                    End Points 
"""
###################################################################


@router.get("/available-models", summary="See all model you pick from")
def available_models():
    return {"models": get_available_models()}


@router.post("/train", summary="Upload CSV, pick a model, train it")
async def train(
    model_name: str,
    target_column: str,
    model_id: str = "default",
    parameters: str = "{}",  # json string for hyperparams
    file: UploadFile = File(...),  # seperate fastapi params to upload file
):
    params = {}
    # optional params override
    try:
        params = json.loads(parameters)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail="'parameters' must be valid JSON, e.g. '{\"n_estimators\": 200}'",
        )

    # file.file is the file object inside UploadFile
    with file.file as f:
        df = pd.read_csv(f)
    logger.info("CSV loaded — shape: %s", df.shape)

    if target_column not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"target_column '{target_column}' not found. "
            f"Available: {list(df.columns)}",
        )

    df, run_summary, encodings, fitted_scaler, scaled_cols = run_structure(
        df, target_column
    )

    if len(df) < 10:
        raise HTTPException(
            status_code=400,
            detail="Too few rows remain after cleaning. "
            "Check for duplicate or outlier-affected data.",
        )

    X = df.drop(columns=[target_column])
    y = df[target_column]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    logger.info("Train size: %d  Test size: %d", len(X_train), len(X_test))

    model = train_model(model_name, X_train, y_train, parameters=params)
    logger.info("Model trained: %s", model_name)  # which model got trained

    # Store everything needed for evaluate AND predict
    trained_models[model_id] = {
        "model": model,
        "model_name": model_name,
        "X_test": X_test,
        "y_test": y_test,
        "columns": list(X.columns),
        "encodings": encodings,
        "scaler": fitted_scaler,
        "scaled_cols": scaled_cols,
    }
    logger.info(
        "Model saved under id: %s", model_id
    )  # testing model stored in trained_models

    return {
        "status": "trained",
        "model_used": model_name,
        "model_id": model_id,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "summary": run_summary,
    }


@router.get(
    "/evaluate", summary="See accuracy, report and confusion matrix of trained model"
)
def evaluate(model_id: str = "default"):
    if model_id not in trained_models:  # check model exists
        raise HTTPException(
            status_code=404, detail=f"No model found with id: '{model_id}'"
        )

    stored = trained_models[model_id]
    results = evaluate_model(
        stored["model"], stored["X_test"], stored["y_test"], stored["model_name"]
    )
    logger.info("Evaluated model_id=%s", model_id)

    return {
        "model_id": model_id,
        "model_name": stored["model_name"],
        "results": results,  # works for both regression and classification
    }


@router.post("/predict", summary="Send a new row, get prediction or probability")
def predict_row(request: NewRow):
    if request.model_id not in trained_models:
        raise HTTPException(
            status_code=404, detail=f"No model found with id: '{request.model_id}'"
        )

    stored = trained_models[request.model_id]
    model = stored["model"]
    columns = stored["columns"]  # same columns model was trained on
    encodings = stored["encodings"]
    scaler = stored["scaler"]
    scaled_cols = stored["scaled_cols"]

    # exact same preprocessing the training data went through
    row_df = preprocess_row(request.data, columns, encodings, scaler, scaled_cols)
    logger.info(
        "Predicting for model_id=%s — input: %s", request.model_id, request.data
    )

    if request.return_proba:
        result = predict_proba(model, row_df)
        return {"model_id": request.model_id, "probabilities": result}

    result = predict(model, row_df)
    return {"model_id": request.model_id, "prediction": result}
