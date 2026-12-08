
import os
import json
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(BASE_DIR / ".env", override=True)

# Updated Gemini model
MODEL_NAME = "gemini-3.5-flash-lite"


def get_client():
    """Create Gemini API client."""

    load_dotenv(BASE_DIR / ".env", override=True)

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY not found. Check your .env file."
        )

    return genai.Client(api_key=api_key)


def generate_gemini_response(prompt):
    """Generate text using Gemini Interactions API."""

    client = get_client()

    response = client.interactions.create(
        model=MODEL_NAME,
        input=prompt
    )

    return response.output_text


def create_dataset_context(df):

    context = {
        "shape": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1])
        },

        "column_names": df.columns.tolist(),

        "data_types": {
            col: str(dtype)
            for col, dtype in df.dtypes.items()
        },

        "missing_values": {
            col: int(count)
            for col, count in df.isnull().sum().items()
        },

        "duplicate_rows": int(df.duplicated().sum()),

        "statistical_summary": (
            df.describe(include="all")
            .fillna("")
            .to_dict()
        ),

        "sample_data": (
            df.head(10)
            .fillna("")
            .to_dict(orient="records")
        )
    }

    # Numerical correlations
    numeric_df = df.select_dtypes(include="number")

    if numeric_df.shape[1] > 1:

        context["correlation"] = (
            numeric_df.corr()
            .round(3)
            .fillna(0)
            .to_dict()
        )

    # Categorical distributions
    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns

    context["categorical_distributions"] = {}

    for col in categorical_columns:

        context["categorical_distributions"][col] = (
            df[col]
            .value_counts()
            .head(5)
            .to_dict()
        )

    return json.dumps(
        context,
        default=str,
        indent=2
    )


def generate_ai_insights(df):

    dataset_context = create_dataset_context(df)

    prompt = f"""
You are an expert AI Data Analyst.

Analyze the following dataset information.

DATASET INFORMATION:
{dataset_context}

Generate a structured report containing:

1. Dataset Overview
2. Important Findings
3. Missing Value Analysis
4. Numerical and Categorical Insights
5. Correlation Insights
6. Potential Data Quality Problems
7. Recommendations
8. Final Conclusion

IMPORTANT RULES:

- Use only the information provided.
- Do not invent numbers or findings.
- Clearly mention when information is insufficient.
- Explain findings in simple language.
- Use headings and bullet points.
- Make the report useful for a beginner data analyst.
"""

    return generate_gemini_response(prompt)


def ask_data_question(df, question, chat_history=None):

    dataset_context = create_dataset_context(df)

    history_text = ""

    if chat_history:

        for message in chat_history[-8:]:

            history_text += (
                f"\n{message['role']}: "
                f"{message['content']}"
            )

    prompt = f"""
You are an AI Data Analyst chatbot.

Answer the user's question using the dataset information below.

DATASET INFORMATION:
{dataset_context}

PREVIOUS CONVERSATION:
{history_text}

USER QUESTION:
{question}

RULES:

- Answer using the provided dataset information.
- Never invent values or calculations.
- If the answer cannot be determined from the summary
  and sample provided, say so clearly.
- Explain technical terms simply.
- Use tables or bullet points when helpful.
"""

    return generate_gemini_response(prompt)
