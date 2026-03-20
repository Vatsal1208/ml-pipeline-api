import pandas as pd
import numpy as np

# Find outliers using IQR method and return outliers count , bounds , row ,values


def find_outliers_iqr(df, column_name):
    col = df[column_name]
    Q1, Q3 = col.quantile(0.25), col.quantile(0.75)

    # 1.5 * IQR Rule
    spread = Q3 - Q1
    lower = Q1 - 1.5 * spread
    upper = Q3 + 1.5 * spread
    flagged = (col < lower) | (col > upper)

    return {
        "count": int(flagged.sum()),
        "lower_limit": round(lower, 4),
        "upper_limit": round(upper, 4),
        "row_numbers": flagged[flagged].index.tolist(),
        "values": col[flagged].tolist(),
    }


def delete_outlier_rows(df, column_name):
    col = df[column_name]
    Q1, Q3 = col.quantile(0.25), col.quantile(0.75)
    spread = Q3 - Q1

    # keep only rows within limit
    cleaned = df[(col >= Q1 - 1.5 * spread) & (col <= Q3 + 1.5 * spread)]
    removed = len(df) - len(cleaned)
    return cleaned, removed
