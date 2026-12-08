
import nbformat
import pandas as pd
from nbclient import NotebookClient

# Chart types supported by the application
CHART_TYPES = [
    "Histogram",
    "Boxplot",
    "Countplot",
    "Bar Chart"
]


def _plot_code(column, chart):
    """Generate Python code for a selected chart."""

    drawing = {
        "Histogram": [
            "sns.histplot(data=df, x=col, kde=True)",
            "plt.title(f'Histogram of {col}')"
        ],

        "Boxplot": [
            "sns.boxplot(data=df, x=col)",
            "plt.title(f'Boxplot of {col}')"
        ],

        "Countplot": [
            "order = df[col].value_counts().head(15).index",
            "sns.countplot(data=df, y=col, order=order)",
            "plt.title(f'Countplot of {col}')"
        ],

        "Bar Chart": [
            "df[col].value_counts().head(15).plot(kind='bar')",
            "plt.title(f'Top values of {col}')",
            "plt.ylabel('Count')",
            "plt.xticks(rotation=45)"
        ]
    }

    if chart not in drawing:
        raise ValueError(f"Unsupported chart type: {chart}")

    lines = [
        f"col = {column!r}",
        "try:",
        "    plt.figure(figsize=(8, 5))"
    ]

    lines += [
        f"    {line}" for line in drawing[chart]
    ]

    lines += [
        "    plt.tight_layout()",
        "    plt.show()",
        "except Exception as e:",
        "    plt.close()",
        "    print('Could not draw this chart:', e)"
    ]

    return "\n".join(lines)


def _build(df, plots=None):

    # Convert the uploaded dataset into CSV text
    csv_data = df.to_csv(index=False)

    # Validate selected charts
    valid_plots = []

    for plot in plots or []:

        if not isinstance(plot, dict):
            continue

        column = plot.get("column")
        chart = plot.get("chart")

        if column in df.columns and chart in CHART_TYPES:
            valid_plots.append({
                "column": column,
                "chart": chart
            })

    cells = [

        nbformat.v4.new_markdown_cell(
            "# AI Data Analyst - Exploratory Data Analysis\n"
            "Automatically generated dataset analysis notebook."
        ),

        nbformat.v4.new_code_cell(
            "import pandas as pd\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "from io import StringIO\n"
            "%matplotlib inline"
        ),

        nbformat.v4.new_markdown_cell(
            "## 1. Load Dataset"
        ),

        nbformat.v4.new_code_cell(
            f"csv_data = {csv_data!r}\n"
            "df = pd.read_csv(StringIO(csv_data))\n"
            "numeric_cols = df.select_dtypes(include=np.number).columns\n"
            "df.head()"
        ),

        nbformat.v4.new_markdown_cell(
            "## 2. Dataset Overview"
        ),

        nbformat.v4.new_code_cell(
            "print('Dataset Shape:', df.shape)\n"
            "print('\\nColumn Names:')\n"
            "print(df.columns.tolist())\n"
            "print('\\nData Types:')\n"
            "print(df.dtypes)\n"
            "print('\\nDataset Information:')\n"
            "df.info()"
        ),

        nbformat.v4.new_markdown_cell(
            "## 3. Statistical Summary"
        ),

        nbformat.v4.new_code_cell(
            "df.describe(include='all')"
        ),

        nbformat.v4.new_markdown_cell(
            "## 4. Missing Values"
        ),

        nbformat.v4.new_code_cell(
            "missing = df.isnull().sum()\n"
            "print(missing)"
        ),

        nbformat.v4.new_markdown_cell(
            "## 5. Duplicate Records"
        ),

        nbformat.v4.new_code_cell(
            "print('Duplicate rows:', df.duplicated().sum())"
        )
    ]

    # Selected chart section
    cells.append(
        nbformat.v4.new_markdown_cell(
            "## 6. Data Visualization"
        )
    )

    if valid_plots:

        for plot in valid_plots:

            cells.append(
                nbformat.v4.new_markdown_cell(
                    f"### {plot['chart']}: {plot['column']}"
                )
            )

            cells.append(
                nbformat.v4.new_code_cell(
                    _plot_code(
                        plot["column"],
                        plot["chart"]
                    )
                )
            )

    else:

        cells.append(
            nbformat.v4.new_markdown_cell(
                "No charts were selected. "
                "Generating default numerical histograms."
            )
        )

        cells.append(
            nbformat.v4.new_code_cell(
                "for col in numeric_cols:\n"
                "    plt.figure(figsize=(8, 5))\n"
                "    sns.histplot(data=df, x=col, kde=True)\n"
                "    plt.title(f'Distribution of {col}')\n"
                "    plt.tight_layout()\n"
                "    plt.show()"
            )
        )

    # Correlation analysis
    cells += [

        nbformat.v4.new_markdown_cell(
            "## 7. Correlation Analysis"
        ),

        nbformat.v4.new_code_cell(
            "if len(numeric_cols) > 1:\n"
            "    plt.figure(figsize=(10, 6))\n"
            "    sns.heatmap(\n"
            "        df[numeric_cols].corr(),\n"
            "        annot=True,\n"
            "        cmap='coolwarm'\n"
            "    )\n"
            "    plt.title('Correlation Heatmap')\n"
            "    plt.tight_layout()\n"
            "    plt.show()\n"
            "else:\n"
            "    print('Not enough numerical columns for correlation analysis.')"
        ),

        nbformat.v4.new_markdown_cell(
            "## 8. Final Dataset Preview"
        ),

        nbformat.v4.new_code_cell(
            "df.head(10)"
        )
    ]

    # Create notebook
    notebook = nbformat.v4.new_notebook()

    notebook.cells = cells

    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    }

    return notebook, len(valid_plots)


def _execute(notebook, timeout=180):
    """
    Execute notebook cells and save their outputs.
    Returns execution status and error message.
    """

    try:

        from nbclient import NotebookClient

        NotebookClient(
            notebook,
            timeout=timeout,
            kernel_name="python3",
            allow_errors=True
        ).execute()

    except Exception as e:

        return False, f"{type(e).__name__}: {e}"

    failed_cells = sum(
        1
        for cell in notebook.cells
        if cell.cell_type == "code"
        and any(
            output.get("output_type") == "error"
            for output in cell.get("outputs", [])
        )
    )

    if failed_cells:

        return True, (
            f"{failed_cells} notebook cell(s) "
            "encountered errors."
        )

    return True, "Notebook executed successfully."


def build_notebook(df, plots=None, execute=True):
    """
    Build and optionally execute a Jupyter Notebook.

    Parameters:
        df: Uploaded pandas DataFrame
        plots: List of selected charts
        execute: Whether to execute notebook cells

    Returns:
        notebook_json, executed, message
    """

    notebook, number_of_plots = _build(df, plots)

    executed = False
    message = "Notebook generated without execution."

    if execute:

        executed, message = _execute(notebook)

    notebook_json = nbformat.writes(notebook)

    return notebook_json, executed, message


def generate_notebook(df, plots=None, execute=False):
    """
    Backward-compatible function.
    Returns notebook JSON as a string.
    """

    notebook_json, executed, message = build_notebook(
        df,
        plots=plots,
        execute=execute
    )

    return notebook_json
