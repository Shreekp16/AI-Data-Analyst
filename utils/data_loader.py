
import pandas as pd
from io import BytesIO


def load_dataset(uploaded_file):

    file_name = uploaded_file.name.lower()

    file_bytes = uploaded_file.getvalue()

    if file_name.endswith(".csv"):

        df = pd.read_csv(BytesIO(file_bytes))

    elif file_name.endswith((".xlsx", ".xls")):

        df = pd.read_excel(BytesIO(file_bytes))

    else:

        raise ValueError("Unsupported file format")

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    return df
