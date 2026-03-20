import pandas as pd
import numpy as np

# transforming and creating columns so the model gets better input


def LabelEncode(df, column_name):

    data = df.copy()
    data[column_name] = data[column_name].astype("category")
    mapping = dict(enumerate(data[column_name].cat.categories))  # int -> original label
    data[column_name] = data[column_name].cat.codes
    return data, mapping


def apply_label_encoding(df, column_name, mapping):
    """
        Apply a previously fitted label-encoding mapping to a new row / dataframe.
    Unknown categories are mapped to -1(just like pandas cat.codes for unseen vals)
    """
    reverse = {v: k for k, v in mapping.items()}
    data = df.copy()
    data[column_name] = data[column_name].map(reverse).fillna(-1).astype(int)
    return data


def OneHotEncode(df, column_name):

    data = df.copy()
    dummies = pd.get_dummies(data[column_name], prefix=column_name, drop_first=True)
    data = pd.concat([data.drop(columns=[column_name]), dummies], axis=1)
    return data


def bin_data(
    df, column_name, number_of_bins, bin_labels=None, new_column_name="binned"
):
    data = df.copy()
    data[new_column_name] = pd.cut(
        data[column_name], bins=number_of_bins, labels=bin_labels
    )
    return data


def combine_columns(df, first_col, second_col, operation, new_column_name):
    # combination for feature engineering
    data = df.copy()
    ops = {
        "add": data[first_col] + data[second_col],
        "subtract": data[first_col] - data[second_col],
        "multiply": data[first_col] * data[second_col],
        "divide": data[first_col]
        / data[second_col].replace(0, np.nan),  # avoid zero division
    }
    if operation not in ops:
        raise ValueError(f"Unknown operation '{operation}'. Choose from: {list(ops)}")
    data[new_column_name] = ops[operation]
    return data


def log_transform(df, column_name):

    # for skewed columns like salary or price
    # log1p handles zeros
    data = df.copy()
    data[f"{column_name}_log"] = np.log1p(data[column_name])
    return data
