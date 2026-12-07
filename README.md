<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F172A,100:4F46E5&height=200&section=header&text=📊%20AI%20Data%20Analyst&fontSize=46&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Upload%20·%20Clean%20·%20Visualize%20·%20Predict%20·%20Export&descAlignY=58&descSize=18" />

<br/>

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)[![Streamlit](https://img.shields.io/badge/Streamlit-WebApp-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)[![Pandas](https://img.shields.io/badge/Pandas-EDA-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)[![NumPy](https://img.shields.io/badge/NumPy-Computing-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org)[![Matplotlib](https://img.shields.io/badge/Matplotlib-Charts-11557C?style=for-the-badge)](https://matplotlib.org)[![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-Models-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook%20Export-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)

<br/>

> **Upload a dataset → Understand it → Clean it → Predict from it.**
>
> An end-to-end exploratory data analysis web app that turns any CSV or Excel file into summaries, charts,
> cleaning tools, AI insights, prediction models and a ready-to-run Jupyter notebook in seconds.

<br/>

[Live Demo](#live-demo) · [Highlights](#key-highlights) · [Features](#features) · [Workflow](#project-workflow) · [How to Use](#how-to-use) · [Tools Used](#tools-and-technologies-used) · [Setup](#installation-guide) · [Author](#author)

</div>

---

## Live Demo

<div align="center">

### 🔗 [Open the AI Data Analyst app](https://your-app-name.streamlit.app/)
*Upload a CSV or Excel file → Instantly explore, clean and analyze it*

</div>

> Replace the link above with your deployed Streamlit URL.

---

## Problem Statement

Exploring a new dataset usually means writing the same boilerplate code again and again: checking types, hunting for missing values, plotting distributions, cleaning, and then rebuilding it all in a notebook.

**AI Data Analyst** removes that repetition. One upload gives you a complete, interactive analysis, and one click gives you the notebook to reproduce it.

| Without AI Data Analyst | With AI Data Analyst |
|---|---|
| Rewrite EDA code for every dataset | Instant analysis for any CSV or Excel file |
| Cleaning scattered across scripts | Point-and-click cleaning with a change log |
| Manual charts one by one | Charts, correlations and outliers in a few clicks |
| Hard to explain what the data says | AI insights report and a chat assistant |
| Analysis is not reproducible | One-click `.ipynb` export |

---

## Key Highlights

These are the features that make the app stand out.

### 💬 Ask AI: Floating Chat Assistant

> **Ask questions about your dataset in plain English.**

- A floating **💬 Ask AI** button stays available on every tab, so you never leave your analysis.
- Type questions such as *"Which column has the most missing values?"* or *"What affects the target the most?"* and get an answer straight away.
- The chat remembers the conversation, shows a typing indicator, and can be cleared with one click.

### 📱 Fully Responsive Layout

> **Works smoothly on desktop, tablet and phone.**

- Cards, columns, charts and the tab bar adapt to the screen size.
- Tabs wrap onto new lines instead of scrolling sideways.
- Upload happens in the page itself, so phone users do not need to open the sidebar.

### 🧼 Safe Cleaning: Your Original File Is Never Changed

> **Cleaned data is used across the whole app, and your original upload stays untouched.**

- All cleaning is applied to a **copy** of your data.
- Once applied, every tab (Overview, Charts, Correlations, Outliers, AI Insights, Predict, Notebook) automatically uses the cleaned version.
- A clear **"What was changed"** log shows every fix.
- Click **↩ Reset to original** at any time to go back.

### ⬇️ Download the Cleaned Data as CSV

> **Take your cleaned dataset with you.**

- Download the current data with one click from the Cleaning tab.
- The file name tells you which version you have: `<name>_cleaned.csv` or `<name>_original.csv`.
- Pair it with the **Jupyter notebook export** to reproduce your whole analysis elsewhere.

---

## Features

| Tab | What it does |
|---|---|
| 📊 **Overview** | Dataset shape, data health score, first 10 rows, statistical summary |
| 🔤 **Columns & Missing** | Data type of each column and a missing-value report |
| 🧹 **Cleaning** | Trim spaces, convert numbers stored as text, remove duplicates, fill or drop missing values, drop sparse or constant columns, handle outliers (IQR). Shows a change log and lets you reset to the original |
| 📉 **Charts** | Histogram, Boxplot, Countplot and Bar Chart for any column, with an "Add to notebook" option |
| 🔍 **Single Column** | Deep profile of one column: stat tiles and a distribution chart |
| 🔗 **Correlations** | Correlation matrix as a table and a heatmap |
| 🚨 **Outliers** | Boxplot and z-score chart with the detected outliers highlighted |
| 🧠 **AI Insights** | One-click written report with key findings and recommendations |
| 🤖 **Predict** | Automatically picks a target column, compares models, shows loss by model and recommends a model and loss function |
| 📓 **Notebook** | Download a reproducible `.ipynb` with your selected charts |

### Cleaning Options

| Group | Options |
|---|---|
| **Tidy up** | Trim spaces, convert numbers stored as text, remove duplicate rows |
| **Missing values** | Keep, drop rows, or fill (mean, median, 0, most frequent, "Unknown") |
| **Columns** | Drop columns above a missing-% threshold, drop constant columns |
| **Outliers (IQR, 1.5 × IQR)** | Keep, remove rows, or cap values |

---

## Project Workflow

<h2 align="center">Project Workflow</h2>

<table align="center" border="0" style="border: none; border-collapse: collapse;">
<tr>
<td align="center" valign="middle" style="border: none;"><img src="https://img.shields.io/badge/%F0%9F%93%81%201%20UPLOAD-4F46E5?style=for-the-badge"></td>
<td align="center" valign="middle" style="border: none;">➜</td>
<td align="center" valign="middle" style="border: none;"><img src="https://img.shields.io/badge/%F0%9F%93%8A%202%20EXPLORE-0EA5E9?style=for-the-badge"></td>
<td align="center" valign="middle" style="border: none;">➜</td>
<td align="center" valign="middle" style="border: none;"><img src="https://img.shields.io/badge/%F0%9F%A7%B9%203%20CLEAN-10B981?style=for-the-badge"></td>
<td align="center" valign="middle" style="border: none;">➜</td>
<td align="center" valign="middle" style="border: none;"><img src="https://img.shields.io/badge/%F0%9F%93%89%204%20VISUALIZE-F59E0B?style=for-the-badge"></td>
<td align="center" valign="middle" style="border: none;">➜</td>
<td align="center" valign="middle" style="border: none;"><img src="https://img.shields.io/badge/%F0%9F%A7%A0%205%20AI%20INSIGHTS-F43F5E?style=for-the-badge"></td>
</tr>
<tr>
<td align="center" valign="middle" style="border: none;"><img src="https://img.shields.io/badge/%F0%9F%A4%96%206%20PREDICT-06B6D4?style=for-the-badge"></td>
<td align="center" valign="middle" style="border: none;">➜</td>
<td align="center" valign="middle" style="border: none;"><img src="https://img.shields.io/badge/%F0%9F%92%AC%207%20AI%20CHAT-EC4899?style=for-the-badge"></td>
<td align="center" valign="middle" style="border: none;">➜</td>
<td align="center" valign="middle" style="border: none;"><img src="https://img.shields.io/badge/%F0%9F%93%A5%208%20DOWNLOAD-7C3AED?style=for-the-badge"></td>
</tr>
</table>


### Step by Step

| Step | Stage | What happens | Code |
|---|---|---|---|
| 1 | **Load** | The user uploads a `.csv`, `.xlsx` or `.xls` file. It is read into a pandas DataFrame. | `utils/data_loader.py` |
| 2 | **Session reset** | A file signature (name, size, hash) detects a new upload and clears old cleaning options, charts, models and chat history. | `app.py` |
| 3 | **Explore** | Overview, data types, missing values, statistical summary, data health score. | `utils/eda.py` |
| 4 | **Clean** | The chosen options are applied to a **copy** of the original data. A change log is shown. The cleaned data then replaces the original in every tab. | `clean_dataframe()` in `app.py` |
| 5 | **Visualize** | Histogram, boxplot, countplot, bar chart, single-column profile, correlation heatmap, outlier boxplot and z-score chart. | `utils/eda.py` |
| 6 | **AI Insights** | One click generates a written report with key findings and recommendations for your (cleaned) dataset. | `utils/ai_insights.py` |
| 7 | **Predict** | A target column is picked automatically, models are compared, loss by model is charted and a model and loss are recommended. | `utils/predictive_model.py` |
| 8 | **AI Chat** | The floating **💬 Ask AI** button answers questions about your dataset in plain English, with chat history. | `utils/ai_insights.py` |
| 9 | **Download** | Charts added with "Add to notebook" are written into a reproducible `.ipynb`. The cleaned data can also be downloaded as CSV. | `utils/notebook_generator.py` |

### State Handling

- `orig_df` always holds the untouched upload.
- `clean_df` holds the cleaned version, if you applied cleaning. Everything in the app reads from it when present.
- Applying or resetting cleaning clears dependent results (models, insights, selected columns) so nothing stale is shown.
- `nb_plots` holds the charts queued for the notebook export.

```mermaid
flowchart TD
    A[📁 Upload CSV / Excel] --> B[data_loader.load_dataset]
    B --> C{New file?}
    C -- Yes --> D[Reset session state]
    C -- No --> E[Keep current state]
    D --> F[Original DataFrame]
    E --> F
    F --> G[🧹 Cleaning tab]
    G -- Apply cleaning --> H[Cleaned DataFrame]
    G -- Reset --> F
    F --> I[Active DataFrame]
    H --> I
    I --> J[📊 Overview and 🔤 Columns]
    I --> K[📉 Charts and 🔍 Single Column]
    I --> L[🔗 Correlations and 🚨 Outliers]
    I --> M[🧠 AI Insights and 💬 Ask AI]
    I --> N[🤖 Predict]
    K -- Add to notebook --> O[Notebook chart queue]
    L -- Add to notebook --> O
    I --> P[📓 Notebook tab]
    O --> P
    P --> Q[⬇️ Download .ipynb]
    G --> R[⬇️ Download cleaned CSV]
```

### Step by Step

| Step | Stage | What happens | Code |
|---|---|---|---|
| 1 | **Load** | The user uploads a `.csv`, `.xlsx` or `.xls` file. It is read into a pandas DataFrame. | `utils/data_loader.py` |
| 2 | **Session reset** | A file signature (name, size, hash) detects a new upload and clears old cleaning options, charts, models and chat history. | `app.py` |
| 3 | **Explore** | Overview, data types, missing values, statistical summary, data health score. | `utils/eda.py` |
| 4 | **Clean** | The chosen options are applied to a **copy** of the original data. A change log is shown. The cleaned data then replaces the original in every tab. | `clean_dataframe()` in `app.py` |
| 5 | **Visualize** | Histogram, boxplot, countplot, bar chart, single-column profile, correlation heatmap, outlier boxplot and z-score chart. | `utils/eda.py` |
| 6 | **Analyze with AI** | Generate a written insights report, or ask questions in the floating chat. | `utils/ai_insights.py` |
| 7 | **Predict** | A target column is picked automatically, models are compared, loss by model is charted and a model and loss are recommended. | `utils/predictive_model.py` |
| 8 | **Export** | Charts added with "Add to notebook" are written into a reproducible `.ipynb`. The cleaned data can also be downloaded as CSV. | `utils/notebook_generator.py` |

### State Handling

- `orig_df` always holds the untouched upload.
- `clean_df` holds the cleaned version, if you applied cleaning. Everything in the app reads from it when present.
- Applying or resetting cleaning clears dependent results (models, insights, selected columns) so nothing stale is shown.
- `nb_plots` holds the charts queued for the notebook export.

---

## How to Use

```
Upload  →  Explore  →  Clean  →  Re-check  →  Visualize  →  Insights / Predict  →  Export
```

1. **Upload** a `.csv`, `.xlsx` or `.xls` file (the first row must be the header).
2. **Explore** the Overview, Columns & Missing and Single Column tabs to understand your data.
3. **Clean** the data in the Cleaning tab and click **Apply cleaning**. Click **Reset to original** at any time.
4. **Re-check** the Overview to confirm the numbers improved.
5. **Visualize** in Charts, Correlations and Outliers, and click **Add to notebook** for the charts you want to keep.
6. Click **Generate AI insights**, use the floating **💬 Ask AI** button, or run **Predict** to compare models.
7. **Export** the notebook from the Notebook tab and the cleaned data from the Cleaning tab.

---

## App Preview

<p align="center">

<img src="assets/screenshots/overview.png" width="48%" alt="Overview tab" /><img src="assets/screenshots/cleaning.png" width="48%" alt="Cleaning tab" />

</p>

<p align="center"><i>Overview with data health score, and the Cleaning tab with a change log.</i></p>

> Add your screenshots to `assets/screenshots/` and update the file names above.

---

## Tools and Technologies Used

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Web App | Streamlit |
| Data Processing | Pandas, NumPy |
| Visualizations | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn (model comparison in the Predict tab) |
| AI Features | Language model API (AI Insights and Ask AI chat) |
| File Support | CSV, Excel via `openpyxl` (`.xlsx`) and `xlrd` (`.xls`) |
| Notebook Export | Jupyter Notebook (`.ipynb`) |
| UI Styling | Custom HTML + CSS, Manrope font (Google Fonts) |
| Version Control | Git and GitHub |

---

## Project Structure

```text
AI-Data-Analyst/
│
├── app.py                      # Main Streamlit app (UI, theme, tabs)
├── robot_icon_data.py          # App icon (get_icon)
├── requirements.txt            # Python dependencies
│
├── utils/
│   ├── data_loader.py          # load_dataset: reads CSV / Excel
│   ├── eda.py                  # Overview, stats, charts, correlations, outliers
│   ├── ai_insights.py          # generate_ai_insights, ask_data_question
│   ├── predictive_model.py     # train_prediction_models, predict_new_record
│   └── notebook_generator.py   # build_notebook (.ipynb export)
│
├── assets/
│   └── screenshots/            # README screenshots
│
├── README.md
└── .gitignore
```

> Rename `app.py` if your main file has a different name.

---


### Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` inside your virtual environment |
| Excel file will not load | Install `openpyxl` (for `.xlsx`) or `xlrd` (for `.xls`) |
| AI Insights or Ask AI show an error | Check that your API key is set and valid |
| Styling looks different after a Streamlit upgrade | Streamlit's `data-testid` names can change. Inspect the element in your browser and update the CSS selector |

---

## Author

<div align="center">

**Shreenath Pangal**  
*Aspiring Data Scientist*

[![GitHub](https://img.shields.io/badge/GitHub-shreekp16-181717?style=for-the-badge&logo=github)](https://github.com/shreekp16)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/shreenath-pangal-82b4103a8)

*Open to Data Science, ML Engineering, and Analytics roles.*

</div>

---

<div align="center">

**Built with ❤️ for faster, smarter data analysis**

*Found this helpful? Drop a ⭐ — it keeps the project going!*

[![GitHub stars](https://img.shields.io/github/stars/shreekp16/AI-Data-Analyst?style=social)](https://github.com/shreekp16/AI-Data-Analyst)
[![GitHub forks](https://img.shields.io/github/forks/shreekp16/AI-Data-Analyst?style=social)](https://github.com/shreekp16/AI-Data-Analyst/network/members)

© 2026 Shreenath Pangal. All Rights Reserved.

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:4F46E5,100:0F172A&height=120&section=footer" />

</div>
