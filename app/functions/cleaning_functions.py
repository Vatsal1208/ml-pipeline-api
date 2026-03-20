import pandas as pd


def fill_missing_values(df, column_name, strategy, constant_value=None):
    # copy data
    data = df.copy()
    # fill missing value using mean , mode ,median strategy
    if strategy == "mean":
        data[column_name] = data[column_name].fillna(data[column_name].mean())

    elif strategy == "median":
        data[column_name] = data[column_name].fillna(data[column_name].median())

    elif strategy == "mode":
        data[column_name] = data[column_name].fillna(data[column_name].mode()[0])

    elif strategy == "constant":
        data[column_name] = data[column_name].fillna(constant_value)

    else:
        raise ValueError(
            f"Unknown strategy'{strategy}'. Use: mean, median , mode or constant"
        )

    return data


def remove_duplicate_rows(df):
    # track of removed rows
    before = len(df)
    cleaned = df.drop_duplicates()
    removed = before - len(cleaned)
    return cleaned, removed


def remove_column(df, column_name):
    # check if column exist yes-> drop and return columns without dropped , no-> value error and show available columns
    if column_name not in df.columns:
        raise ValueError(
            f"Column '{column_name}' not found. Available: {list(df.columns)}"
        )
    return df.drop(columns=[column_name])


def get_summary(df):
    # summary of data
    return {
        "rows": len(df),
        "columns": list(df.columns),
        "missing_count": df.isnull().sum().to_dict(),
        "missing_percent": (df.isnull().mean() * 100).round(2).to_dict(),
        "types": df.dtypes.astype(str).to_dict(),
        "preview": df.head(3).to_dict(orient="records"),
    }
