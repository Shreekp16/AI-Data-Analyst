
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import matplotlib.pyplot as plt

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    LabelEncoder,
    OneHotEncoder
)


# =====================================================
# 1. DATASET OVERVIEW
# =====================================================

def dataset_overview(df):

    return {
        "Total Rows": df.shape[0],
        "Total Columns": df.shape[1],
        "Missing Values": int(df.isnull().sum().sum()),
        "Duplicate Rows": int(df.duplicated().sum()),
        "Memory Usage (KB)": round(
            df.memory_usage(deep=True).sum() / 1024, 2
        )
    }


# =====================================================
# 2. DATA TYPES
# =====================================================

def column_information(df):

    result = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Unique Values": df.nunique().values,
        "Missing Values": df.isnull().sum().values
    })

    return result


# =====================================================
# 3. MISSING VALUE ANALYSIS
# =====================================================

def missing_value_analysis(df):

    missing_count = df.isnull().sum()

    missing_percentage = (
        df.isnull().sum() / len(df) * 100
    ).round(2)

    result = pd.DataFrame({
        "Missing Count": missing_count,
        "Missing Percentage": missing_percentage
    })

    return result


# =====================================================
# 4. STATISTICAL SUMMARY
# =====================================================

def statistical_summary(df):

    return df.describe(include="all").transpose()


# =====================================================
# 5. DATA CLEANING
# =====================================================

def data_cleaning(
    df,
    remove_duplicates=False,
    missing_strategy=None
):

    cleaned_df = df.copy()

    if remove_duplicates:
        cleaned_df = cleaned_df.drop_duplicates()

    if missing_strategy == "Drop Rows":
        cleaned_df = cleaned_df.dropna()

    elif missing_strategy == "Mean":
        numeric_cols = cleaned_df.select_dtypes(
            include=np.number
        ).columns

        cleaned_df[numeric_cols] = cleaned_df[
            numeric_cols
        ].fillna(cleaned_df[numeric_cols].mean())

    elif missing_strategy == "Median":
        numeric_cols = cleaned_df.select_dtypes(
            include=np.number
        ).columns

        cleaned_df[numeric_cols] = cleaned_df[
            numeric_cols
        ].fillna(cleaned_df[numeric_cols].median())

    elif missing_strategy == "Mode":
        for col in cleaned_df.columns:

            if cleaned_df[col].isnull().any():

                mode_values = cleaned_df[col].mode()

                if not mode_values.empty:
                    cleaned_df[col] = cleaned_df[
                        col
                    ].fillna(mode_values.iloc[0])

    return cleaned_df


# =====================================================
# 6. DATA VISUALIZATION
# =====================================================

def visualization(df, column, chart_type):

    if column not in df.columns:
        raise ValueError("Column not found")

    fig, ax = plt.subplots(figsize=(9, 5))

    if chart_type == "Histogram":

        if not pd.api.types.is_numeric_dtype(df[column]):
            plt.close(fig)
            raise ValueError("Histogram requires a numerical column")

        sns.histplot(
            data=df,
            x=column,
            kde=True,
            ax=ax
        )

    elif chart_type == "Boxplot":

        if not pd.api.types.is_numeric_dtype(df[column]):
            plt.close(fig)
            raise ValueError("Boxplot requires a numerical column")

        sns.boxplot(
            data=df,
            y=column,
            ax=ax
        )

    elif chart_type == "Countplot":

        sns.countplot(
            data=df,
            x=column,
            ax=ax
        )

        ax.tick_params(axis="x", rotation=45)

    elif chart_type == "Bar Chart":

        if not pd.api.types.is_numeric_dtype(df[column]):
            plt.close(fig)
            raise ValueError("Bar chart requires numerical values")

        df[column].value_counts().head(20).plot(
            kind="bar",
            ax=ax
        )

    else:
        plt.close(fig)
        raise ValueError("Unsupported chart type")

    ax.set_title(f"{chart_type} - {column}")
    plt.tight_layout()

    return fig


# =====================================================
# 7. UNIVARIATE ANALYSIS
# =====================================================

def univariate_analysis(df, column):

    if column not in df.columns:
        raise ValueError("Column not found")

    data = df[column]

    result = {
        "Column": column,
        "Data Type": str(data.dtype),
        "Unique Values": int(data.nunique()),
        "Missing Values": int(data.isnull().sum())
    }

    if pd.api.types.is_numeric_dtype(data):

        result.update({
            "Mean": data.mean(),
            "Median": data.median(),
            "Mode": data.mode().iloc[0] if not data.mode().empty else None,
            "Standard Deviation": data.std(),
            "Minimum": data.min(),
            "Maximum": data.max(),
            "Skewness": data.skew(),
            "Kurtosis": data.kurt()
        })

    else:

        result.update({
            "Mode": data.mode().iloc[0] if not data.mode().empty else None,
            "Top Categories": data.value_counts().head(10).to_dict()
        })

    return result


# =====================================================
# 8. BIVARIATE ANALYSIS
# =====================================================

def bivariate_analysis(df, column1, column2):

    if column1 not in df.columns or column2 not in df.columns:
        raise ValueError("Invalid column selection")

    if (
        pd.api.types.is_numeric_dtype(df[column1])
        and pd.api.types.is_numeric_dtype(df[column2])
    ):

        correlation = df[column1].corr(df[column2])

        return {
            "Analysis Type": "Numerical vs Numerical",
            "Correlation": correlation,
            "Relationship": (
                "Positive" if correlation > 0
                else "Negative" if correlation < 0
                else "No linear correlation"
            )
        }

    elif (
        not pd.api.types.is_numeric_dtype(df[column1])
        and pd.api.types.is_numeric_dtype(df[column2])
    ):

        return df.groupby(
            column1,
            observed=False
        )[column2].agg(
            ["mean", "median", "count"]
        )

    elif (
        pd.api.types.is_numeric_dtype(df[column1])
        and not pd.api.types.is_numeric_dtype(df[column2])
    ):

        return df.groupby(
            column2,
            observed=False
        )[column1].agg(
            ["mean", "median", "count"]
        )

    else:

        return pd.crosstab(
            df[column1],
            df[column2]
        )


# =====================================================
# 9. MULTIVARIATE ANALYSIS
# =====================================================

def multivariate_analysis(df):

    numeric_df = df.select_dtypes(include=np.number)

    if numeric_df.shape[1] < 2:
        return None

    return numeric_df.corr()


# =====================================================
# 10. FEATURE ENGINEERING
# =====================================================

def feature_engineering(
    df,
    column,
    operation
):

    result_df = df.copy()

    if column not in result_df.columns:
        raise ValueError("Column not found")

    if operation == "Standard Scaling":

        if not pd.api.types.is_numeric_dtype(result_df[column]):
            raise ValueError("Scaling requires numerical data")

        scaler = StandardScaler()

        result_df[column + "_scaled"] = scaler.fit_transform(
            result_df[[column]]
        )

    elif operation == "MinMax Scaling":

        if not pd.api.types.is_numeric_dtype(result_df[column]):
            raise ValueError("Scaling requires numerical data")

        scaler = MinMaxScaler()

        result_df[column + "_scaled"] = scaler.fit_transform(
            result_df[[column]]
        )

    elif operation == "Label Encoding":

        encoder = LabelEncoder()

        result_df[column + "_encoded"] = encoder.fit_transform(
            result_df[column].fillna("Missing").astype(str)
        )

    elif operation == "One Hot Encoding":

        encoded = pd.get_dummies(
            result_df[column],
            prefix=column,
            dummy_na=True,
            dtype=int
        )

        result_df = pd.concat(
            [result_df, encoded],
            axis=1
        )

    elif operation == "Binning":

        if not pd.api.types.is_numeric_dtype(result_df[column]):
            raise ValueError("Binning requires numerical data")

        result_df[column + "_binned"] = pd.cut(
            result_df[column],
            bins=4
        )

    else:

        raise ValueError("Unsupported feature engineering operation")

    return result_df


# =====================================================
# 11. OUTLIER DETECTION
# =====================================================

def outlier_detection(df, column, method="IQR"):

    if column not in df.columns:
        raise ValueError("Column not found")

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError("Outlier detection requires numerical data")

    data = df[column].dropna()

    if method == "IQR":

        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = data[
            (data < lower_bound) |
            (data > upper_bound)
        ]

    elif method == "Z-Score":

        mean = data.mean()
        std = data.std()

        if std == 0 or pd.isna(std):
            return data.iloc[0:0]

        z_scores = (data - mean) / std

        outliers = data[abs(z_scores) > 3]

    else:

        raise ValueError("Unsupported outlier method")

    return outliers


# =====================================================
# 12. CORRELATION ANALYSIS
# =====================================================

def correlation_analysis(df):

    numeric_df = df.select_dtypes(include=np.number)

    if numeric_df.shape[1] < 2:
        return None

    return numeric_df.corr()


# =====================================================
# 13. INTERACTIVE PLOTLY VISUALIZATION
# =====================================================

def interactive_visualization(
    df,
    chart_type,
    x_column,
    y_column=None
):

    if x_column not in df.columns:
        raise ValueError("X column not found")

    if y_column is not None and y_column not in df.columns:
        raise ValueError("Y column not found")

    if chart_type == "Scatter":

        if y_column is None:
            raise ValueError("Select a Y column")

        fig = px.scatter(
            df,
            x=x_column,
            y=y_column,
            title=f"{x_column} vs {y_column}"
        )

    elif chart_type == "Line":

        if y_column is None:
            raise ValueError("Select a Y column")

        fig = px.line(
            df,
            x=x_column,
            y=y_column,
            title=f"{x_column} vs {y_column}"
        )

    elif chart_type == "Bar":

        if y_column is None:
            fig = px.bar(
                df[x_column].value_counts().head(20),
                title=f"Distribution of {x_column}"
            )
        else:
            fig = px.bar(
                df,
                x=x_column,
                y=y_column,
                title=f"{x_column} vs {y_column}"
            )

    else:

        raise ValueError("Unsupported Plotly chart type")

    return fig
