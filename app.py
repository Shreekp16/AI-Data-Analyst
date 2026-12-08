import base64
import datetime
import html
import inspect
import io
import json
import numbers
import re


import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from robot_icon_data import get_icon
from utils.data_loader import load_dataset
from utils.notebook_generator import build_notebook
from utils.eda import (
    dataset_overview,
    column_information,
    missing_value_analysis,
    statistical_summary,
    visualization,
    univariate_analysis,
    multivariate_analysis,
    outlier_detection,
)
from utils.ai_insights import generate_ai_insights, ask_data_question
from utils.predictive_model import train_prediction_models, predict_new_record

# Chat placeholders registered on every rerun (used by the Ask AI popup)
chat_slots = []

# ------------------------------------------------------------------
# Page setup
# ------------------------------------------------------------------
st.set_page_config(
    page_title="AI Data Analyst",
    page_icon=get_icon(),
    layout="wide",
    initial_sidebar_state="auto",
)

# ------------------------------------------------------------------
# Theme + responsive CSS  (no visible scrollbars anywhere)
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #0F172A;
        --muted: #64748B;
        --paper: #F3F5FA;
        --card: #FFFFFF;
        --line: #E5E9F2;
        --primary: #4F46E5;
        --primary-dark: #3730A3;
        --primary-soft: #EEF0FF;
        --mint: #10B981;
        --amber: #F59E0B;
        --coral: #F43F5E;
        --shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px rgba(15,23,42,.06);
        --shadow-lg: 0 2px 4px rgba(15,23,42,.06), 0 18px 40px rgba(79,70,229,.16);
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Manrope', sans-serif;
        color: var(--ink);
    }
    .stApp {
        background:
            radial-gradient(900px 420px at 100% -5%, rgba(79,70,229,.10), transparent 60%),
            radial-gradient(700px 380px at -5% 15%, rgba(16,185,129,.08), transparent 60%),
            var(--paper);
    }

    /* ---------- NO SCROLLBARS (content still scrolls with wheel / touch) ---------- */
    html, body, * { scrollbar-width: none !important; -ms-overflow-style: none !important; }
    *::-webkit-scrollbar { display: none !important; width: 0 !important; height: 0 !important; }

    #MainMenu, footer { visibility: hidden; }
    header[data-testid="stHeader"] { background: transparent; }

    .block-container {
        padding-top: 2rem; padding-bottom: 5rem; max-width: 1200px;
        padding-left: 2rem; padding-right: 2rem;
    }
    .stApp, .block-container { overflow-x: clip; overflow-y: visible; }
    img, svg, canvas { max-width: 100%; height: auto; }

    h1, h2, h3, h4 { letter-spacing: -0.015em; }

    /* ---------- Columns wrap instead of squeezing ---------- */
    div[data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 1rem !important; }
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
        min-width: min(280px, 100%) !important;
    }

    /* ---------- Hero ---------- */
    .hero {
        position: relative; overflow: hidden;
        background:
            radial-gradient(520px 260px at 92% 0%, rgba(16,185,129,.35), transparent 65%),
            radial-gradient(600px 320px at 0% 100%, rgba(244,63,94,.22), transparent 65%),
            linear-gradient(135deg, #1E1B4B 0%, #3730A3 55%, #4F46E5 100%);
        border-radius: 24px; padding: 2.6rem 2.8rem; margin-bottom: 1.4rem; color: #fff;
        box-shadow: var(--shadow-lg);
    }
    .hero::after {
        content: ""; position: absolute; inset: 0; pointer-events: none;
        background-image: radial-gradient(rgba(255,255,255,.16) 1px, transparent 1px);
        background-size: 22px 22px;
        -webkit-mask-image: linear-gradient(120deg, transparent 35%, #000 100%);
        mask-image: linear-gradient(120deg, transparent 35%, #000 100%);
    }
    .hero > * { position: relative; z-index: 1; }
    .hero h1 {
        font-size: clamp(1.9rem, 5vw, 2.9rem); font-weight: 800;
        letter-spacing: -0.03em; margin: 0 0 .5rem 0; color: #fff; line-height: 1.1;
    }
    .hero p { margin: 0; font-size: clamp(.95rem, 2.2vw, 1.08rem); color: #C7D2FE; max-width: 620px; line-height: 1.55; }
    .chips { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1.3rem; }
    .chip {
        background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.28);
        color: #fff; padding: .35rem .9rem; border-radius: 999px;
        font-size: .82rem; font-weight: 600; overflow-wrap: anywhere;
        backdrop-filter: blur(6px);
    }

    /* ---------- Upload area ---------- */
    div[data-testid="stExpander"] {
        background: var(--card); border: 1px solid var(--line) !important;
        border-radius: 16px; margin-bottom: 1.2rem; box-shadow: var(--shadow);
    }
    div[data-testid="stExpander"] summary { font-weight: 700; }
    div[data-testid="stFileUploaderDropzone"] {
        border: 2px dashed #A5B4FC; border-radius: 16px; background: #F7F8FF;
        transition: background .15s ease, border-color .15s ease;
    }
    div[data-testid="stFileUploaderDropzone"]:hover { background: var(--primary-soft); border-color: var(--primary); }

    /* ---------- Inputs ---------- */
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, div[data-baseweb="base-input"] {
        border-radius: 12px !important; border-color: var(--line) !important; background: #fff;
    }
    div[data-baseweb="select"] > div:focus-within, div[data-baseweb="input"] > div:focus-within {
        border-color: var(--primary) !important; box-shadow: 0 0 0 3px rgba(79,70,229,.15) !important;
    }
    label[data-testid="stWidgetLabel"] p { font-weight: 600; color: var(--ink); }
    div[data-testid="stAlert"] { border-radius: 14px; border: 1px solid var(--line); }

    /* ---------- Metric cards ---------- */
    .mgrid {
        display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
        gap: .9rem; margin-bottom: 1.1rem;
    }
    .mcard {
        position: relative; overflow: hidden;
        background: var(--card); border: 1px solid var(--line);
        border-radius: 18px; padding: 1rem 1.2rem 1rem 1.35rem; min-width: 0;
        box-shadow: var(--shadow);
    }
    .mcard::before {
        content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px;
        background: var(--primary);
    }
    .mcard:nth-child(4n+2)::before { background: var(--mint); }
    .mcard:nth-child(4n+3)::before { background: var(--amber); }
    .mcard:nth-child(4n+4)::before { background: var(--coral); }
    .mcard span { display: block; color: var(--muted); font-weight: 600; font-size: .84rem; text-transform: capitalize; }
    .mcard b {
        display: block; font-weight: 800; color: var(--ink);
        font-size: clamp(1.25rem, 3vw, 1.75rem); overflow-wrap: anywhere; margin-top: .15rem;
        letter-spacing: -0.02em;
    }
    .mcard small { color: var(--muted); font-size: .8rem; }
    .mcard.text b { font-size: clamp(1rem, 2.2vw, 1.12rem); line-height: 1.4; font-weight: 700; letter-spacing: 0; }

    /* ---------- Key / value list ---------- */
    .kv {
        background: var(--card); border: 1px solid var(--line);
        border-radius: 16px; overflow: hidden; margin-bottom: 1rem; box-shadow: var(--shadow);
    }
    .kv-row {
        display: flex; justify-content: space-between; align-items: baseline;
        gap: 1rem; padding: .65rem 1.1rem; border-bottom: 1px solid #EEF1F6;
    }
    .kv-row:nth-child(even) { background: #FAFBFE; }
    .kv-row:last-child { border-bottom: 0; }
    .kv-row span { color: var(--muted); font-size: .88rem; font-weight: 600; text-transform: capitalize; }
    .kv-row b { font-weight: 700; text-align: right; overflow-wrap: anywhere; max-width: 65%; }

    /* ---------- Tabs: wrapping pill bar (never scrolls) ---------- */
    div[data-testid="stTabs"] [data-baseweb="tab-list"],
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px; padding: 8px; flex-wrap: wrap;
        background: rgba(255,255,255,.9);
        border: 1px solid var(--line); border-radius: 18px;
        overflow: visible !important;
        box-shadow: var(--shadow);
        backdrop-filter: blur(8px);
    }

    /* Hide scroll arrows */
    div[data-testid="stTabs"] [data-baseweb="tab-list"] button[kind],
    .stTabs [data-baseweb="tab-list"] button[kind] { display: none; }

    /* Normal tab */
    div[data-testid="stTabs"] button[role="tab"],
    .stTabs button[role="tab"] {
        height: 42px; padding: 0 16px; border-radius: 12px;
        background: transparent !important; color: var(--muted);
        border: 0 !important; border-bottom: 0 !important;
        white-space: nowrap; flex-shrink: 0;
        transition: background .15s ease, color .15s ease, box-shadow .15s ease;
    }
    div[data-testid="stTabs"] button[role="tab"] p,
    .stTabs button[role="tab"] p {
        margin: 0; font-size: .9rem; font-weight: 600;
        white-space: nowrap; line-height: 1.2; color: inherit;
    }
    div[data-testid="stTabs"] button[role="tab"]:hover,
    .stTabs button[role="tab"]:hover {
        background: var(--primary-soft) !important; color: var(--primary) !important;
    }

    /* Selected tab */
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"],
    .stTabs button[role="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #4F46E5, #6366F1) !important;
        color: #fff !important;
        box-shadow: 0 6px 16px rgba(79, 70, 229, .35);
    }
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] p,
    .stTabs button[role="tab"][aria-selected="true"] p { color: #fff !important; }

    /* Remove the red underline and the grey line under the bar */
    div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
    div[data-testid="stTabs"] [data-baseweb="tab-border"],
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display: none !important; height: 0 !important;
        background: transparent !important;
    }

    div[data-testid="stTabs"] [data-baseweb="tab-panel"],
    .stTabs [data-baseweb="tab-panel"] { padding-top: 1.3rem; }

    /* ---------- Section panels ---------- */
    .panel {
        position: relative; overflow: hidden;
        background: var(--card); border: 1px solid var(--line);
        border-radius: 18px; padding: 1.15rem 1.4rem 1.15rem 1.7rem; margin-bottom: 1.1rem;
        box-shadow: var(--shadow);
    }
    .panel::before {
        content: ""; position: absolute; left: 0; top: 14px; bottom: 14px; width: 5px;
        border-radius: 0 6px 6px 0; background: linear-gradient(180deg, #4F46E5, #10B981);
    }
    .panel h3 { margin: 0 0 .2rem 0; font-size: 1.2rem; font-weight: 800; }
    .panel p { margin: 0; color: var(--muted); font-size: .93rem; line-height: 1.5; }

    /* ---------- Health meter ---------- */
    .health {
        background: var(--card); border: 1px solid var(--line); border-radius: 18px;
        padding: 1.15rem 1.5rem; margin-bottom: 1.1rem; box-shadow: var(--shadow);
    }
    .health-top { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; flex-wrap: wrap; }
    .health-top h3 { margin: 0; font-size: 1.1rem; font-weight: 800; }
    .health-top b { font-size: clamp(1.3rem, 4vw, 1.8rem); font-weight: 800; letter-spacing: -0.02em; }
    .track { height: 12px; background: #EEF1F6; border-radius: 999px; overflow: hidden; margin: .7rem 0 .5rem; }
    .fill { height: 100%; border-radius: 999px; }
    .health small { color: var(--muted); }

    /* ---------- Cleaning log ---------- */
    .clog {
        background: var(--card); border: 1px solid var(--line); border-radius: 16px;
        padding: .6rem 1.1rem; margin-bottom: 1rem; box-shadow: var(--shadow);
    }
    .clog div { padding: .45rem 0; border-bottom: 1px solid #EEF1F6; font-size: .92rem; }
    .clog div:last-child { border-bottom: 0; }

    /* ---------- Buttons ---------- */
    .stButton > button, .stDownloadButton > button {
        background: linear-gradient(135deg, #4F46E5, #6366F1); color: #fff; border: 0;
        border-radius: 12px; padding: .62rem 1.4rem; font-weight: 700;
        box-shadow: 0 4px 12px rgba(79,70,229,.28);
        transition: transform .12s ease, box-shadow .15s ease, filter .15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        color: #fff; filter: brightness(1.08); transform: translateY(-1px);
        box-shadow: 0 8px 18px rgba(79,70,229,.35);
    }
    .stButton > button:active, .stDownloadButton > button:active { transform: translateY(0); }
    .stButton > button:disabled { background: #CBD5E1; box-shadow: none; color: #fff; }
    .stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
        outline: 3px solid var(--amber); outline-offset: 2px;
    }
    .stButton > button p, .stDownloadButton > button p { color: #fff; }

    /* ---------- Tables ---------- */
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line); border-radius: 14px; overflow: hidden; max-width: 100%;
        box-shadow: var(--shadow);
    }

    /* ---------- Chart images ---------- */
    div[data-testid="stImage"] img, div[data-testid="stPyplot"] img {
        border-radius: 16px; border: 1px solid var(--line); background: #fff; box-shadow: var(--shadow);
    }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #1E1B4B 100%);
        border-right: 0;
    }
    section[data-testid="stSidebar"] * { color: #E2E8F0; }
    section[data-testid="stSidebar"] h2 { font-size: 1.15rem; font-weight: 800; color: #fff; }
    section[data-testid="stSidebar"] h3 { font-size: .98rem; font-weight: 700; margin-top: 1rem; }

    /* Light box ("Loaded Placement.csv"): black text */
    section[data-testid="stSidebar"] div[data-testid="stAlert"],
    section[data-testid="stSidebar"] div[data-testid="stAlert"] *,
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] *,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] * {
        color: #000000 !important;
    }

    /* ---------- Column profile ---------- */
    .colhead { display: flex; align-items: center; gap: .6rem; flex-wrap: wrap; margin: .2rem 0 1rem 0; }
    .colname { font-size: 1.4rem; font-weight: 800; overflow-wrap: anywhere; letter-spacing: -0.02em; }
    .badge {
        background: var(--primary-soft); color: var(--primary-dark); padding: .25rem .8rem;
        border-radius: 999px; font-size: .8rem; font-weight: 700; border: 1px solid #DDE1FF;
    }
    .tiles {
        display: grid; grid-template-columns: repeat(auto-fill, minmax(130px, 1fr));
        gap: .75rem; margin-bottom: 1rem;
    }
    .tile {
        background: var(--card); border: 1px solid var(--line); border-radius: 14px;
        padding: .8rem 1rem; min-width: 0; box-shadow: var(--shadow);
    }
    .tile span {
        display: block; color: var(--muted); font-size: .78rem; font-weight: 600;
        text-transform: capitalize; margin-bottom: .15rem;
    }
    .tile b { font-size: 1.25rem; font-weight: 800; overflow-wrap: anywhere; letter-spacing: -0.02em; }

    /* ---------- Floating Ask AI button ---------- */
    div[data-testid="stPopover"] {
        position: fixed; right: 1.5rem; bottom: 1.5rem; z-index: 999; width: auto !important;
    }
    div[data-testid="stPopover"] > div > button, div[data-testid="stPopover"] > button {
        background: linear-gradient(135deg, #4F46E5, #7C3AED); color: #fff; border: 0; border-radius: 999px;
        padding: .8rem 1.4rem; font-weight: 800;
        box-shadow: 0 12px 28px rgba(79, 70, 229, .45);
    }
    div[data-testid="stPopover"] button:hover { filter: brightness(1.08); color: #fff; }
    div[data-testid="stPopover"] button * { color: #fff !important; }
    div[data-testid="stPopoverBody"] {
        width: min(420px, 92vw) !important; max-width: 92vw;
        padding: 0 !important; overflow: hidden !important;
        border-radius: 22px !important;
        background: #F1F3FB !important;
        border: 1px solid #C7CDF5 !important;
        box-shadow: 0 24px 60px rgba(15, 23, 42, 0.28) !important;
    }
    div[data-testid="stPopoverBody"] > div { border: none !important; }
    div[data-testid="stPopoverBody"] [data-testid="stVerticalBlock"] { gap: 0 !important; }

    /* ---------- Chat (Ask AI popup) ---------- */
    .wa-head {
        display: flex; align-items: center; gap: .75rem; padding: .85rem 1.1rem;
        background: linear-gradient(135deg, #1E1B4B, #4F46E5); color: #fff;
    }
    .wa-head .wa-av {
        width: 38px; height: 38px; border-radius: 50%; background: rgba(255,255,255,.18);
        display: flex; align-items: center; justify-content: center; font-size: 1.15rem;
        border: 1px solid rgba(255,255,255,.3);
    }
    .wa-head b { display: block; font-size: .96rem; color: #fff; }
    .wa-head small { color: #86EFAC; font-size: .75rem; }

    .wa-wrap {
        height: 340px; overflow-y: auto; display: flex; flex-direction: column-reverse;
        background: #F1F3FB;
    }
    .wa-wrap.tall { height: 430px; }
    .wa-inner {
        min-height: 100%; flex-shrink: 0; padding: 18px 14px 12px;
        display: flex; flex-direction: column; gap: 9px;
    }
    .wa-row { display: flex; width: 100%; }
    .wa-row.user { justify-content: flex-end; }
    .wa-bubble {
        max-width: 84%; padding: 9px 13px 6px; font-size: .9rem; line-height: 1.45;
        color: var(--ink); overflow-wrap: anywhere; box-shadow: 0 1px 3px rgba(15,23,42,.10);
    }
    .wa-bubble.assistant { background: #fff; border-radius: 4px 16px 16px 16px; border: 1px solid #E5E9F2; }
    .wa-bubble.user { background: linear-gradient(135deg, #4F46E5, #6366F1); color: #fff; border-radius: 16px 4px 16px 16px; }
    .wa-bubble code { background: rgba(15,23,42,.07); padding: 0 .3em; border-radius: 4px; }
    .wa-bubble.user code { background: rgba(255,255,255,.2); }
    .wa-meta { font-size: .66rem; color: #94A3B8; text-align: right; margin-top: 2px; }
    .wa-bubble.user .wa-meta { color: #C7D2FE; }

    .wa-typing { display: flex; gap: 4px; padding: 12px 14px; }
    .wa-typing i {
        width: 7px; height: 7px; border-radius: 50%; background: #A5B4FC;
        animation: wa-bounce 1.2s infinite ease-in-out;
    }
    .wa-typing i:nth-child(2) { animation-delay: .15s; }
    .wa-typing i:nth-child(3) { animation-delay: .3s; }
    @keyframes wa-bounce {
        0%, 60%, 100% { transform: translateY(0); opacity: .5; }
        30% { transform: translateY(-4px); opacity: 1; }
    }

    /* Bottom bar of the chat (the only st.form in this app is the chat form) */
    div[data-testid="stForm"] {
        background: #fff; border: 0 !important; border-top: 1px solid #E5E9F2 !important;
        border-radius: 0 0 22px 22px; padding: 10px 12px !important;
    }
    div[data-testid="stForm"] div[data-testid="stHorizontalBlock"] {
        flex-wrap: nowrap !important; align-items: center; gap: 8px !important;
    }
    div[data-testid="stForm"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
    div[data-testid="stForm"] div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
        min-width: 0 !important; flex: 1 1 0 !important;
    }
    div[data-testid="stForm"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child,
    div[data-testid="stForm"] div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:last-child {
        flex: 0 0 46px !important; width: 46px !important; min-width: 46px !important;
    }
    div[data-testid="stForm"] div[data-testid="stTextInput"] > div > div {
        background: #F1F3FB; border: 0; border-radius: 999px; padding: 2px 12px;
    }
    div[data-testid="stForm"] div[data-testid="stTextInput"] input { font-size: .92rem; }
    div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] button {
        width: 46px !important; height: 46px !important; min-width: 46px; padding: 0 !important;
        border-radius: 50% !important; background: linear-gradient(135deg, #4F46E5, #7C3AED) !important;
        border: 0 !important; color: #fff !important; font-size: 1.1rem;
        box-shadow: 0 6px 14px rgba(79,70,229,.4);
    }
    div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] button:hover { filter: brightness(1.1); }

    /* ---------- Empty state ---------- */
    .empty {
        background: var(--card); border: 2px dashed #C7CDF5;
        border-radius: 22px; padding: 2.8rem 2rem; text-align: center; box-shadow: var(--shadow);
    }
    .empty h2 { margin: 0 0 .4rem 0; font-weight: 800; letter-spacing: -0.02em; }
    .empty p { color: var(--muted); margin: 0 auto; max-width: 480px; line-height: 1.55; }
    .steps { display: flex; gap: 1rem; margin-top: 1.2rem; flex-wrap: wrap; }
    .step {
        flex: 1 1 200px; background: var(--card); border: 1px solid var(--line);
        border-radius: 18px; padding: 1.1rem 1.3rem; box-shadow: var(--shadow);
    }
    .step b { display: block; margin-bottom: .25rem; color: var(--primary-dark); }
    .step span { color: var(--muted); font-size: .9rem; line-height: 1.5; }

    .footer { text-align: center; color: var(--muted); font-size: .85rem; margin-top: 2.8rem; }

    /* ---------- Tablet ---------- */
    @media (max-width: 900px) {
        .block-container { padding-left: 1.2rem; padding-right: 1.2rem; padding-top: 1.5rem; }
        .hero { padding: 2rem 1.8rem; }
    }

    /* ---------- Phone ---------- */
    @media (max-width: 640px) {
        .block-container { padding-left: .8rem; padding-right: .8rem; padding-top: 1rem; }
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
            flex: 1 1 100% !important; min-width: 100% !important;
        }
        .hero { padding: 1.5rem 1.25rem; border-radius: 18px; margin-bottom: 1rem; }
        .panel { padding: .95rem 1rem .95rem 1.4rem; border-radius: 16px; }
        .panel h3 { font-size: 1.08rem; }
        .stTabs [data-baseweb="tab"] { height: 38px; padding: 0 12px; }
        .stTabs [data-baseweb="tab"] p { font-size: .85rem; }
        .mgrid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .6rem; }
        .mgrid .mcard:last-child:nth-child(odd) { grid-column: 1 / -1; }
        .mcard { padding: .75rem .85rem .75rem 1.1rem; }
        .empty { padding: 1.8rem 1.1rem; }
        div[data-testid="stPopover"] { right: 1rem; bottom: 1rem; }
        .stButton > button, .stDownloadButton > button { width: 100%; }
        div[data-baseweb="select"] > div { min-height: 46px; }
    }

    @media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
INDIGO, AMBER, CORAL, MINT = "#4F46E5", "#F59E0B", "#F43F5E", "#10B981"
INK, MUTED, LINE, GRID = "#0F172A", "#64748B", "#E5E9F2", "#EEF1F6"

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "font.family": "sans-serif",
})


def panel(title: str, text: str = ""):
    st.markdown(
        f'<div class="panel"><h3>{title}</h3><p>{text}</p></div>',
        unsafe_allow_html=True,
    )


def metric_grid(items):
    """Responsive metric cards. items = [(label, value, optional note, optional 'text'), ...]"""
    cards = ""
    for item in items:
        label, value = item[0], item[1]
        note = item[2] if len(item) > 2 else ""
        css = "mcard text" if len(item) > 3 and item[3] == "text" else "mcard"
        note_html = f"<small>{html.escape(str(note))}</small>" if note else ""
        cards += (
            f'<div class="{css}"><span>{html.escape(str(label))}</span>'
            f"<b>{html.escape(str(value))}</b>{note_html}</div>"
        )
    st.markdown(f'<div class="mgrid">{cards}</div>', unsafe_allow_html=True)


def show_df(data):
    """Show a table. Short tables are sized to fit, so they need no inner scrollbar."""
    kwargs = {}
    if isinstance(data, pd.DataFrame) and len(data) <= 60:
        kwargs["height"] = (len(data) + 1) * 35 + 3
    try:
        st.dataframe(data, width="stretch", **kwargs)
    except Exception:
        st.dataframe(data, use_container_width=True, **kwargs)


def fmt_bytes(n):
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def _fmt(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, numbers.Integral):
        return f"{int(v):,}"
    if isinstance(v, numbers.Real):
        return f"{float(v):,.2f}"
    return html.escape(str(v))


def render_analysis(result):
    """Show whatever univariate_analysis returns as clean stat cards / tables."""
    if isinstance(result, pd.DataFrame):
        show_df(result)
        return

    if isinstance(result, pd.Series):
        result = result.to_dict()

    if isinstance(result, dict):
        simple = {
            k: v for k, v in result.items()
            if v is None or isinstance(v, (numbers.Number, str, bool))
        }
        complex_items = {k: v for k, v in result.items() if k not in simple}

        if simple:
            rows = "".join(
                f'<div class="kv-row"><span>{html.escape(str(k).replace("_", " "))}</span>'
                f"<b>{_fmt(v)}</b></div>"
                for k, v in simple.items()
            )
            st.markdown(f'<div class="kv">{rows}</div>', unsafe_allow_html=True)

        for k, v in complex_items.items():
            st.markdown(f"**{str(k).replace('_', ' ').title()}**")
            if isinstance(v, (pd.DataFrame, pd.Series)):
                show_df(v)
            else:
                st.write(v)
        return

    st.write(result)


def _style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LINE)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_axisbelow(True)


def column_chart(df, col):
    """Histogram for numeric columns, top values for the rest."""
    fig, ax = plt.subplots(figsize=(6, 3.8))
    series = df[col].dropna()

    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        ax.hist(series, bins=30, color=INDIGO, edgecolor="white", alpha=0.95)
        ax.set_ylabel("Count")
    else:
        counts = series.astype(str).value_counts().head(10)[::-1]
        ax.barh(counts.index, counts.values, color=INDIGO)
        ax.set_xlabel("Count")

    ax.set_title(str(col), loc="left", fontsize=12, fontweight="bold", color=INK)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plain(v):
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, numbers.Integral):
        return f"{int(v):,}"
    if isinstance(v, numbers.Real):
        return f"{float(v):,.2f}"
    return str(v)


def overview_cards(result):
    """Show dataset_overview() as clean cards instead of raw JSON."""
    if isinstance(result, pd.Series):
        result = result.to_dict()
    if isinstance(result, dict):
        metric_grid([(k, plain(v)) for k, v in result.items()])
    elif isinstance(result, pd.DataFrame):
        show_df(result)
    else:
        st.write(result)


def outlier_chart(df, col, outliers):
    """Vertical boxplot with outliers highlighted."""
    data = pd.to_numeric(df[col], errors="coerce").dropna()
    vals = pd.to_numeric(outliers, errors="coerce").dropna()
    if len(vals) > 2000:
        vals = vals.sample(2000, random_state=0)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.boxplot(
        data, vert=True, widths=0.5, showfliers=False, patch_artist=True,
        boxprops=dict(facecolor="#EEF0FF", edgecolor=INDIGO, linewidth=1.5),
        medianprops=dict(color=INDIGO, linewidth=2.5),
        whiskerprops=dict(color=INDIGO, linewidth=1.5),
        capprops=dict(color=INDIGO, linewidth=1.5),
    )
    if len(vals):
        jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(vals))
        ax.scatter(
            np.ones(len(vals)) + jitter, vals, color=CORAL, s=26, alpha=0.75,
            zorder=3, edgecolor="white", linewidth=0.5, label=f"Outliers ({len(outliers):,})",
        )
        ax.legend(frameon=False, loc="upper right", fontsize=9)

    ax.set_xticks([])
    ax.set_title(f"{col}: boxplot", loc="left", fontsize=12, fontweight="bold", color=INK)
    ax.grid(axis="y", color=GRID)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def zscores(df, col):
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    std = s.std(ddof=0)
    z = (s - s.mean()) / std if std else s * 0
    return s, z


def zscore_chart(df, col, outliers, limit=3):
    """Z-score of every value, outliers highlighted, with threshold lines."""
    s, z = zscores(df, col)
    is_out = s.index.isin(outliers.index)
    zv = z.values

    normal_pos = np.where(~is_out)[0]
    if len(normal_pos) > 4000:
        normal_pos = np.random.default_rng(1).choice(normal_pos, 4000, replace=False)
    out_pos = np.where(is_out)[0]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(normal_pos, zv[normal_pos], s=8, color=INDIGO, alpha=0.35, label="Normal")
    if len(out_pos):
        ax.scatter(
            out_pos, zv[out_pos], s=22, color=CORAL, alpha=0.85,
            edgecolor="white", linewidth=0.4, label=f"Outliers ({len(out_pos):,})",
        )
    ax.axhline(0, color="#94A3B8", linewidth=1)
    for y in (limit, -limit):
        ax.axhline(y, color=AMBER, linestyle="--", linewidth=1.4)
    ax.text(len(zv) * 0.99, limit, f"+{limit}", color=AMBER, ha="right", va="bottom", fontsize=9, fontweight="bold")
    ax.text(len(zv) * 0.99, -limit, f"−{limit}", color=AMBER, ha="right", va="top", fontsize=9, fontweight="bold")

    ax.set_xlabel("Row position", color=MUTED)
    ax.set_ylabel("Z-score", color=MUTED)
    ax.set_title(f"{col}: z-scores", loc="left", fontsize=12, fontweight="bold", color=INK)
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    _style_axes(ax)
    fig.tight_layout()
    return fig


# ---------------- Notebook ----------------
@st.cache_data(show_spinner="Building your notebook...", max_entries=8)
def make_notebook(_df, file_key, plots_key):
    """Cached: rebuilt only when the file, the cleaning or the chosen charts change."""
    plots = [{"column": c, "chart": t} for c, t in plots_key]
    return build_notebook(_df, plots)


def notebook_payload(res):
    """Pick the notebook out of whatever build_notebook returns (1, 2 or 3 values)."""
    items = list(res) if isinstance(res, (tuple, list)) else [res]
    for it in items:
        if isinstance(it, dict) and "cells" in it:
            return json.dumps(it, indent=2).encode("utf-8")
        if isinstance(it, (bytes, bytearray)) and b'"cells"' in it:
            return bytes(it)
        if isinstance(it, str) and '"cells"' in it:
            return it.encode("utf-8")
    first = items[0] if items else ""
    if isinstance(first, (bytes, bytearray)):
        return bytes(first)
    if isinstance(first, str):
        return first.encode("utf-8")
    return json.dumps(first, indent=2, default=str).encode("utf-8")


def add_history_to_notebook(nb_bytes, history):
    """Append the prediction history to the notebook as a markdown + code cell."""
    try:
        nb = json.loads(nb_bytes.decode("utf-8"))
        rows = json.loads(pd.DataFrame(history).to_json(orient="records"))
        nb["cells"].append({
            "cell_type": "markdown", "metadata": {},
            "source": f"## Prediction history\n\n{len(rows)} prediction(s) made in the app.",
        })
        nb["cells"].append({
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": "import pandas as pd\n\nhistory = pd.DataFrame(" + repr(rows) + ")\nhistory",
        })
        return json.dumps(nb, indent=2).encode("utf-8")
    except Exception:
        return nb_bytes


# ---------------- Models ----------------
LOSS_WORDS = ("loss", "mae", "mse", "rmse", "error")


@st.cache_resource(show_spinner=False, max_entries=4)
def cached_train(_df, data_key, target):
    """Cached: the same data + target never trains twice."""
    return train_prediction_models(_df, target)


# ---------------- Result formatting (works for any dataset) ----------------
# name -> (symbol, multiplier to base unit, grouping style)
FORMATS = {
    "Plain number": None,
    "₹ Rupees": ("₹", 1, "in"),
    "₹ Thousand": ("₹", 1e3, "in"),
    "₹ Lakh": ("₹", 1e5, "in"),
    "₹ Crore": ("₹", 1e7, "in"),
    "$ Dollars": ("$", 1, "intl"),
    "$ Thousand": ("$", 1e3, "intl"),
    "$ Million": ("$", 1e6, "intl"),
}
FORMAT_OPTIONS = list(FORMATS.keys())

# Column names that suggest the target is an amount of money
MONEY_SUBSTRINGS = (
    "price", "salary", "income", "revenue", "amount", "profit", "wage",
    "expense", "budget", "payment", "charges", "earning", "package",
)
MONEY_TOKENS = {"cost", "fare", "rent", "fee", "fees", "pay", "sales", "ctc", "mrp"}


def looks_like_money(name):
    n = str(name).lower()
    if any(w in n for w in MONEY_SUBSTRINGS):
        return True
    return bool(set(re.findall(r"[a-z]+", n)) & MONEY_TOKENS)


def default_format(target_name, series):
    """Plain number unless the column looks like money; then guess a sensible unit."""
    if not looks_like_money(target_name):
        return "Plain number"
    s = pd.to_numeric(series, errors="coerce").dropna()
    med = float(s.median()) if len(s) else 0.0
    return "₹ Lakh" if med < 10000 else "₹ Rupees"


def is_integer_like(series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    return bool(len(s)) and bool(np.all(np.mod(s, 1) == 0))


def indian_group(n):
    """86660000 -> '8,66,60,000' (Indian digit grouping)."""
    s = str(int(abs(n)))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", head)
        s = head + "," + tail
    return ("-" if n < 0 else "") + s


def format_value(v, fmt, int_like=False):
    """Return (readable text, full-amount note) for one number."""
    v = float(v)
    spec = FORMATS.get(fmt)
    if spec is None:
        return (f"{v:,.0f}" if int_like else f"{v:,.2f}"), ""

    sym, mult, style = spec
    base = v * mult
    a = abs(base)
    sign = "-" if base < 0 else ""

    if style == "in":
        if a >= 1e7:
            txt = f"{sign}{sym}{a / 1e7:,.2f} Crore"
        elif a >= 1e5:
            txt = f"{sign}{sym}{a / 1e5:,.2f} Lakh"
        elif a >= 1e3:
            txt = f"{sign}{sym}{a / 1e3:,.2f} Thousand"
        else:
            txt = f"{sign}{sym}{a:,.0f}"
        note = f"≈ {sym}{indian_group(round(base))}"
    else:
        if a >= 1e9:
            txt = f"{sign}{sym}{a / 1e9:,.2f} Billion"
        elif a >= 1e6:
            txt = f"{sign}{sym}{a / 1e6:,.2f} Million"
        elif a >= 1e3:
            txt = f"{sign}{sym}{a / 1e3:,.2f} Thousand"
        else:
            txt = f"{sign}{sym}{a:,.2f}"
        note = f"≈ {sym}{round(base):,}"
    return txt, note


def model_names(results):
    """Names of the models in the trainer's results table."""
    if not isinstance(results, pd.DataFrame) or results.empty:
        return []
    for c in results.columns:
        if str(c).strip().lower() in ("model", "models", "model name", "name", "algorithm"):
            return results[c].astype(str).tolist()
    if results.index.dtype == object:
        return results.index.astype(str).tolist()
    return results.iloc[:, 0].astype(str).tolist()


def loss_columns(results):
    """Numeric columns of the results table that are losses / errors."""
    if not isinstance(results, pd.DataFrame):
        return []
    return [
        c for c in results.columns
        if any(w in str(c).lower() for w in LOSS_WORDS)
        and pd.to_numeric(results[c], errors="coerce").notna().any()
    ]


def loss_chart(results, names, col):
    """Horizontal bars of one loss measure. The lowest loss (best) is highlighted."""
    vals = pd.to_numeric(results[col], errors="coerce").reset_index(drop=True)
    data = pd.DataFrame({"model": names[: len(vals)], "loss": vals}).dropna()
    data = data.sort_values("loss", ascending=False)

    fig, ax = plt.subplots(figsize=(6.4, max(2.2, 0.55 * len(data) + 1)))
    best = data["loss"].min()
    colors = [INDIGO if v == best else "#C7CBF5" for v in data["loss"]]
    ax.barh(data["model"], data["loss"], color=colors)
    for y, v in enumerate(data["loss"]):
        ax.text(v, y, f" {v:,.4g}", va="center", fontsize=9, color=INK)
    ax.set_title(f"{col} by model", loc="left", fontsize=12, fontweight="bold", color=INK)
    ax.grid(axis="x", color=GRID)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def render_column_profile(df, col):
    """Header, stat tiles and distribution chart for one column."""
    series = df[col]
    missing = int(series.isna().sum())
    pct = (missing / len(df) * 100) if len(df) else 0

    tiles = [
        ("Unique values", f"{series.nunique():,}"),
        ("Missing", f"{missing:,}"),
        ("Missing %", f"{pct:.1f}%"),
    ]

    result = univariate_analysis(df, col)
    if isinstance(result, pd.Series):
        result = result.to_dict()

    leftovers = None
    if isinstance(result, dict):
        skip = ("missing", "unique", "dtype", "data type")
        leftovers = {}
        for k, v in result.items():
            label = str(k).replace("_", " ")
            if v is None or isinstance(v, (numbers.Number, str, bool)):
                if not any(w in label.lower() for w in skip):
                    tiles.append((label, _fmt(v)))
            else:
                leftovers[k] = v
    else:
        leftovers = result

    st.markdown(
        f'<div class="colhead"><span class="colname">{html.escape(str(col))}</span>'
        f'<span class="badge">{html.escape(str(series.dtype))}</span></div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2, gap="large")

    with left:
        grid = "".join(
            f'<div class="tile"><span>{html.escape(str(k))}</span><b>{v}</b></div>'
            for k, v in tiles
        )
        st.markdown(f'<div class="tiles">{grid}</div>', unsafe_allow_html=True)
        if leftovers:
            render_analysis(leftovers)

    with right:
        fig = column_chart(df, col)
        st.pyplot(fig)
        plt.close(fig)


def render_health(score):
    color = MINT if score >= 90 else AMBER if score >= 75 else CORAL
    label = "Excellent" if score >= 90 else "Good" if score >= 75 else "Needs attention"
    st.markdown(
        f'<div class="health"><div class="health-top"><h3>Data health</h3>'
        f'<b style="color:{color}">{score:.0f}/100 · {label}</b></div>'
        f'<div class="track"><div class="fill" style="width:{score}%;background:{color}"></div></div>'
        f"<small>Average of complete cells and unique rows. Higher is better.</small></div>",
        unsafe_allow_html=True,
    )


def _extract_outlier_series(df, col, raw):
    """Normalize outlier_detection output into a Series of outlier values."""
    if isinstance(raw, pd.Series):
        return raw.dropna()
    if isinstance(raw, pd.DataFrame):
        if col in raw.columns:
            return raw[col].dropna()
        if not raw.empty:
            return raw.iloc[:, 0].dropna()
    if isinstance(raw, dict):
        for key in ("outliers", "values", "outlier_values"):
            if key in raw and raw[key] is not None:
                return pd.Series(raw[key]).dropna()
        if "indices" in raw and raw["indices"] is not None:
            return df.loc[df.index.isin(raw["indices"]), col].dropna()
    return pd.Series(dtype=float)


def _infer_target_column(df):
    """Pick a default target column without showing a Target column selector."""
    non_id = [
        c for c in df.columns
        if str(c).strip().lower() not in ("id", "index", "unnamed: 0")
    ]
    candidates = non_id or list(df.columns)
    for col in reversed(candidates):
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            if df[col].nunique(dropna=True) > 1:
                return col
    return candidates[-1]


def _recommend_model_and_loss(df, target_col, numeric_cols, missing_pct):
    """Heuristic model & loss guidance tailored to the loaded dataset."""
    rows, cols = df.shape
    target_series = df[target_col].dropna()
    is_numeric_target = (
        pd.api.types.is_numeric_dtype(target_series)
        and not pd.api.types.is_bool_dtype(target_series)
    )
    unique_targets = target_series.nunique()

    if is_numeric_target and unique_targets > 10:
        task_type = "Regression"
        primary_loss = "RMSE" if missing_pct < 10 else "MAE"
        secondary_loss = "MAE" if primary_loss == "RMSE" else "Huber / MAE"
        if rows < 500 or cols <= 5:
            best_model = "Ridge Regression / Random Forest Regressor"
            reason = (
                f"With {rows:,} rows and {cols} columns, regularized linear or tree models "
                "avoid overfitting while staying easy to inspect."
            )
        else:
            best_model = "Gradient Boosting / Random Forest Regressor"
            reason = (
                f"Tabular data with {rows:,} rows and {len(numeric_cols)} numeric columns "
                "benefits from tree ensembles that capture non-linear feature interactions."
            )
        loss_reason = (
            "RMSE penalizes large prediction errors heavily; "
            "MAE is safer when the data is skewed or has outliers."
        )
    else:
        task_type = "Classification"
        primary_loss = "Log Loss (Cross-Entropy)"
        secondary_loss = "Accuracy / F1-Score"
        if rows < 500:
            best_model = "Logistic Regression / Random Forest Classifier"
            reason = (
                f"Smaller datasets ({rows:,} rows) generalize reliably with regularized "
                "linear classifiers or shallow/bagged trees."
            )
        else:
            best_model = "Gradient Boosting / Random Forest Classifier"
            reason = (
                f"Tree ensembles handle mixed features, non-linear boundaries and "
                f"{missing_pct:.1f}% overall missingness well across {rows:,} rows."
            )
        loss_reason = (
            "Log Loss evaluates probability calibration; "
            "pair it with Accuracy or F1 depending on class balance."
        )

    return {
        "task_type": task_type,
        "best_model": best_model,
        "primary_loss": primary_loss,
        "secondary_loss": secondary_loss,
        "reason": reason,
        "loss_reason": loss_reason,
    }


# ---------------- Data cleaning ----------------
NUM_STRATS = ["Keep as is", "Drop rows", "Fill with mean", "Fill with median", "Fill with 0"]
CAT_STRATS = ["Keep as is", "Drop rows", "Fill with most frequent", "Fill with 'Unknown'"]
OUT_METHODS = ["Keep as is", "Remove rows (IQR)", "Cap values (IQR)"]


def _is_real_numeric(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def clean_dataframe(src, o):
    """Apply the chosen cleaning steps to a copy of src. Returns (cleaned_df, log)."""
    d = src.copy()
    log = []

    # 1. Trim spaces, turn empty strings into missing values
    if o["strip"]:
        text_cols = d.select_dtypes(include=["object", "string"]).columns
        for c in text_cols:
            d[c] = d[c].map(lambda v: v.strip() if isinstance(v, str) else v)
            d[c] = d[c].replace("", np.nan)
        if len(text_cols):
            log.append(f"Trimmed spaces in {len(text_cols)} text column(s); empty text became missing.")

    # 2. Numbers stored as text -> numeric
    if o["numtext"]:
        fixed = []
        for c in d.select_dtypes(include=["object", "string"]).columns:
            s = d[c]
            non_null = int(s.notna().sum())
            if non_null == 0:
                continue
            conv = pd.to_numeric(
                s.astype(str).str.replace(",", "", regex=False), errors="coerce"
            ).where(s.notna())
            if conv.notna().sum() / non_null >= 0.98:
                d[c] = conv
                fixed.append(str(c))
        if fixed:
            log.append("Converted text to numbers: " + ", ".join(fixed) + ".")

    # 3. Drop columns that are mostly empty
    if o["col_thresh"] < 100:
        cols = [c for c in d.columns if d[c].isna().mean() * 100 > o["col_thresh"]]
        if cols:
            d = d.drop(columns=cols)
            log.append(
                f"Dropped {len(cols)} column(s) with more than {o['col_thresh']}% missing: "
                + ", ".join(map(str, cols)) + "."
            )

    # 4. Drop constant columns
    if o["drop_const"]:
        cols = [c for c in d.columns if d[c].nunique(dropna=True) <= 1]
        if cols and len(cols) < len(d.columns):
            d = d.drop(columns=cols)
            log.append(f"Dropped {len(cols)} constant column(s): " + ", ".join(map(str, cols)) + ".")

    # 5. Duplicate rows
    if o["dups"]:
        n = int(d.duplicated().sum())
        if n:
            d = d.drop_duplicates()
            log.append(f"Removed {n:,} duplicate row(s).")

    # 6. Missing values
    num_cols = [c for c in d.columns if _is_real_numeric(d[c])]
    cat_cols = [c for c in d.columns if c not in num_cols]

    if o["num_strat"] == "Drop rows" and num_cols:
        subset = [c for c in num_cols if d[c].isna().any()]
        if subset:
            n = len(d)
            d = d.dropna(subset=subset)
            log.append(f"Dropped {n - len(d):,} row(s) with missing numeric values.")
    elif o["num_strat"].startswith("Fill"):
        filled = 0
        for c in num_cols:
            miss = int(d[c].isna().sum())
            if not miss:
                continue
            if o["num_strat"] == "Fill with mean":
                val = d[c].mean()
            elif o["num_strat"] == "Fill with median":
                val = d[c].median()
            else:
                val = 0
            if pd.isna(val):
                continue
            d[c] = d[c].fillna(val)
            filled += miss
        if filled:
            log.append(f"Filled {filled:,} missing numeric value(s) ({o['num_strat'].lower()}).")

    if o["cat_strat"] == "Drop rows" and cat_cols:
        subset = [c for c in cat_cols if d[c].isna().any()]
        if subset:
            n = len(d)
            d = d.dropna(subset=subset)
            log.append(f"Dropped {n - len(d):,} row(s) with missing text/category values.")
    elif o["cat_strat"].startswith("Fill"):
        filled = 0
        for c in cat_cols:
            miss = int(d[c].isna().sum())
            if not miss:
                continue
            if o["cat_strat"] == "Fill with most frequent":
                mode = d[c].mode(dropna=True)
                if not len(mode):
                    continue
                val = mode.iloc[0]
            else:
                val = "Unknown"
            d[c] = d[c].astype(object).fillna(val)
            filled += miss
        if filled:
            log.append(f"Filled {filled:,} missing text/category value(s) ({o['cat_strat'].lower()}).")

    # 7. Outliers (IQR rule, 1.5 x IQR)
    if o["out_method"] != "Keep as is":
        cols = [c for c in o["out_cols"] if c in d.columns and _is_real_numeric(d[c])]
        bounds = {}
        for c in cols:
            q1, q3 = d[c].quantile(0.25), d[c].quantile(0.75)
            iqr = q3 - q1
            if pd.notna(iqr) and iqr > 0:
                bounds[c] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)

        if o["out_method"] == "Remove rows (IQR)" and bounds:
            mask = pd.Series(False, index=d.index)
            for c, (lo, hi) in bounds.items():
                mask |= (d[c] < lo) | (d[c] > hi)
            n = int(mask.sum())
            if n:
                d = d[~mask]
                log.append(f"Removed {n:,} row(s) containing outliers in {len(bounds)} column(s).")
        elif o["out_method"] == "Cap values (IQR)" and bounds:
            capped = 0
            for c, (lo, hi) in bounds.items():
                capped += int(((d[c] < lo) | (d[c] > hi)).sum())
                d[c] = d[c].clip(lo, hi)
            if capped:
                log.append(f"Capped {capped:,} outlier value(s) to the IQR limits in {len(bounds)} column(s).")

    if not log:
        log.append("No changes were needed for the selected options.")

    return d.reset_index(drop=True), log


def _after_data_change():
    """Clear everything that depends on the old shape of the data."""
    s = st.session_state
    for key in ("model_result", "trained_target", "pred_history", "ai_insights", "fmt_target"):
        s.pop(key, None)
    for key in list(s.keys()):
        if key.startswith("pred_feat_"):
            s.pop(key, None)
    for key in ("viz_column", "viz_chart", "univariate", "outlier_col", "loss_metric_sel", "outlier_nb_msg"):
        s.pop(key, None)
    s["clean_version"] = s.get("clean_version", 0) + 1


def _apply_cleaning():
    s = st.session_state
    src = s["orig_df"]
    opts = {
        "strip": s.get("cl_strip", True),
        "numtext": s.get("cl_numtext", True),
        "col_thresh": s.get("cl_col_thresh", 100),
        "drop_const": s.get("cl_const", False),
        "dups": s.get("cl_dups", True),
        "num_strat": s.get("cl_num_strat", "Keep as is"),
        "cat_strat": s.get("cl_cat_strat", "Keep as is"),
        "out_method": s.get("cl_out_method", "Keep as is"),
        "out_cols": s.get("cl_out_cols", []),
    }
    try:
        new, log = clean_dataframe(src, opts)
    except Exception as e:
        s["clean_msg"] = ("error", f"Cleaning failed: {e}")
        return
    if new.empty or new.shape[1] == 0:
        s["clean_msg"] = (
            "error",
            "These options would remove every row or column, so nothing was applied. "
            "Try gentler options (for example fill instead of drop).",
        )
        return

    s["clean_df"] = new
    s["clean_log"] = log
    s["clean_msg"] = ("success", f"Cleaning applied: {len(src):,} → {len(new):,} rows.")
    s["nb_plots"] = [p for p in s.get("nb_plots", []) if p["column"] in new.columns]
    _after_data_change()


def _reset_cleaning():
    s = st.session_state
    for key in ("clean_df", "clean_log"):
        s.pop(key, None)
    s["clean_msg"] = ("info", "Back to the original uploaded data.")
    _after_data_change()


# ---------------- Chat (Ask AI popup) ----------------
def format_msg(text):
    """Escape HTML, then allow **bold**, `code`, bullets and line breaks."""
    t = html.escape(str(text))
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    t = re.sub(r"^\s*[-*]\s+", "• ", t, flags=re.M)
    return t.replace("\n", "<br>")


def chat_html(messages, typing=False, tall=False):
    """Whole chat thread as one HTML block."""

    def bubble(role, body, ts=""):
        meta = f'<div class="wa-meta">{html.escape(ts)}</div>' if ts else ""
        return f'<div class="wa-row {role}"><div class="wa-bubble {role}">{body}{meta}</div></div>'

    rows = ""
    if not messages:
        rows += bubble("assistant", "Need help? 😎<br>Ask me anything about your dataset.")
    for m in messages:
        role = "user" if m["role"] == "user" else "assistant"
        rows += bubble(role, format_msg(m["content"]), m.get("time", ""))
    if typing:
        rows += (
            '<div class="wa-row assistant"><div class="wa-bubble assistant wa-typing">'
            "<i></i><i></i><i></i></div></div>"
        )

    head = (
        '<div class="wa-head"><span class="wa-av">🤖</span>'
        "<div><b>AI Data Analyst</b><small>● online</small></div></div>"
        if tall else ""
    )
    cls = "wa-wrap tall" if tall else "wa-wrap"
    return f'{head}<div class="{cls}"><div class="wa-inner">{rows}</div></div>'


def ask_ai(df, question, history):
    """Call ask_data_question with or without history, depending on its signature."""
    try:
        params = inspect.signature(ask_data_question).parameters
    except (TypeError, ValueError):
        params = {}
    takes_history = len(params) >= 3 or any(
        p.kind == p.VAR_POSITIONAL for p in params.values()
    )
    if takes_history:
        return ask_data_question(df, question, history)
    return ask_data_question(df, question)


def _clear_chat():
    st.session_state["chat_messages"] = []


def _now():
    return datetime.datetime.now().strftime("%I:%M %p").lstrip("0")


def chat_ui(df, prefix, tall=False):
    """One chat window. Use a different prefix for every place it appears."""
    messages = st.session_state.setdefault("chat_messages", [])

    slot = st.empty()
    chat_slots.append((slot, tall))
    slot.markdown(chat_html(messages, tall=tall), unsafe_allow_html=True)

    # Type box sits directly under the conversation
    with st.form(f"{prefix}_form", clear_on_submit=True):
        c_in, c_btn = st.columns([6, 1])
        text = c_in.text_input(
            "Message",
            placeholder="Type a message...",
            label_visibility="collapsed",
            key=f"{prefix}_text",
        )
        sent = c_btn.form_submit_button("➤")

    def repaint(typing=False):
        for s, t in chat_slots:
            s.markdown(chat_html(messages, typing=typing, tall=t), unsafe_allow_html=True)

    if sent and text and text.strip():
        question = text.strip()
        history = [{"role": m["role"], "content": m["content"]} for m in messages]
        messages.append({"role": "user", "content": question, "time": _now()})
        repaint(typing=True)
        try:
            answer = ask_ai(df, question, history)
        except Exception as e:
            answer = f"⚠️ Sorry, something went wrong: {e}"
        messages.append({"role": "assistant", "content": str(answer), "time": _now()})
        repaint()


# ------------------------------------------------------------------
# Hero (rebuilt after the file loads so it can show file details)
# ------------------------------------------------------------------
hero_slot = st.empty()

# ------------------------------------------------------------------
# Upload (in the page, so it works on phones without opening the sidebar)
# ------------------------------------------------------------------
has_file = st.session_state.get("main_uploader") is not None

with st.expander("📁 Upload or change dataset", expanded=not has_file):
    uploaded_file = st.file_uploader(
        "Upload a CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        key="main_uploader",
        help="Supported formats: .csv, .xlsx, .xls",
    )
    st.caption("Your file is processed in this session only.")

df, load_error = None, None
if uploaded_file:
    try:
        df = load_dataset(uploaded_file)
    except Exception as e:
        load_error = e

# ------------------------------------------------------------------
# New file? Reset state. Cleaned data? Swap it in for the whole app.
# ------------------------------------------------------------------
file_signature = None
is_cleaned = False
if df is not None:
    file_signature = (
        uploaded_file.name,
        getattr(uploaded_file, "size", 0),
        hash(uploaded_file.getvalue()),
    )

    if st.session_state.get("nb_file") != file_signature:
        st.session_state["nb_file"] = file_signature
        st.session_state["nb_plots"] = []
        for key in list(st.session_state.keys()):
            if key.startswith(("pred_feat_", "cl_", "clean_")):
                st.session_state.pop(key, None)
        for key in (
            "ai_insights", "model_result", "trained_target",
            "pred_history", "outlier_nb_msg", "value_format", "fmt_target",
        ):
            st.session_state.pop(key, None)
        st.session_state["chat_messages"] = []

    st.session_state["orig_df"] = df
    if st.session_state.get("clean_df") is not None:
        df = st.session_state["clean_df"]
        is_cleaned = True

chips = ""
if df is not None:
    size = getattr(uploaded_file, "size", 0)
    chips = (
        '<div class="chips">'
        f'<span class="chip">📄 {html.escape(uploaded_file.name)}</span>'
        f'<span class="chip">{df.shape[0]:,} rows × {df.shape[1]:,} columns</span>'
        f'<span class="chip">{fmt_bytes(size)}</span>'
        + ('<span class="chip">🧹 cleaned data</span>' if is_cleaned else "")
        + "</div>"
    )

hero_slot.markdown(
    f"""
    <div class="hero">
        <h1>AI Data Analyst</h1>
        <p>Upload a dataset and get a full exploratory analysis in seconds:
        summaries, charts, correlations, outliers, cleaning and a ready-to-run notebook.</p>
        {chips}
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("## About")
    st.write("Upload a CSV or Excel file to get an automatic exploratory data analysis.")

    if df is not None:
        st.success(f"Loaded **{uploaded_file.name}**")
        st.caption(f"{df.shape[0]:,} rows · {df.shape[1]:,} columns")
        if is_cleaned:
            st.info("🧹 The app is using your cleaned data. Reset it in the Cleaning tab.")

# ------------------------------------------------------------------
# Main content
# ------------------------------------------------------------------
if load_error is not None:
    st.error(f"Could not read this file: {load_error}")
    st.caption("Check that it is a valid CSV or Excel sheet with a header row.")

elif df is not None:
    try:
        orig_df = st.session_state["orig_df"]

        total_cells = df.shape[0] * df.shape[1]
        missing_total = int(df.isna().sum().sum())
        missing_pct = (missing_total / total_cells * 100) if total_cells else 0
        duplicates = int(df.duplicated().sum())
        numeric_columns = df.select_dtypes(include="number").columns.tolist()

        (
            tab_overview, tab_columns, tab_clean, tab_viz, tab_uni, tab_multi,
            tab_out, tab_ai, tab_ml, tab_export,
        ) = st.tabs([
            "📊 Overview",
            "🔤 Columns & Missing",
            "🧹 Cleaning",
            "📉 Charts",
            "🔍 Single Column",
            "🔗 Correlations",
            "🚨 Outliers",
            "🧠 AI Insights",
            "🤖 Predict",
            "📓 Notebook",
        ])

        # ---------------- Overview ----------------
        with tab_overview:
            panel("Dataset overview", "A quick look at the shape and contents of your data.")
            overview_cards(dataset_overview(df))

            uniq_pct = (1 - duplicates / len(df)) * 100 if len(df) else 100
            render_health((100 - missing_pct + uniq_pct) / 2)

            st.markdown("**Preview (first 10 rows)**")
            show_df(df.head(10))

            panel("Statistical summary", "Count, mean, spread and quartiles for each column.")
            show_df(statistical_summary(df))

        # ---------------- Columns & Missing ----------------
        with tab_columns:
            left, right = st.columns(2)

            with left:
                panel("Data types", "What kind of data each column holds.")
                show_df(column_information(df))

            with right:
                panel("Missing values", "Columns with gaps that may need cleaning.")
                show_df(missing_value_analysis(df))

        # ---------------- Cleaning ----------------
        with tab_clean:
            panel(
                "Data cleaning",
                "Choose what to fix, then click Apply. The whole app then uses the cleaned data. "
                "Your original file is never changed.",
            )

            o_missing = int(orig_df.isna().sum().sum())
            o_dups = int(orig_df.duplicated().sum())
            metric_grid([
                ("Rows", f"{len(df):,}", f"Original: {len(orig_df):,}"),
                ("Columns", f"{df.shape[1]:,}", f"Original: {orig_df.shape[1]:,}"),
                ("Missing cells", f"{missing_total:,}", f"Original: {o_missing:,}"),
                ("Duplicate rows", f"{duplicates:,}", f"Original: {o_dups:,}"),
            ])

            orig_numeric = [c for c in orig_df.columns if _is_real_numeric(orig_df[c])]

            st.markdown("**1 · Tidy up**")
            t1, t2, t3 = st.columns(3)
            t1.checkbox("Trim spaces in text", value=True, key="cl_strip")
            t2.checkbox("Convert numbers stored as text", value=True, key="cl_numtext")
            t3.checkbox("Remove duplicate rows", value=True, key="cl_dups")

            st.markdown("**2 · Missing values**")
            m1, m2 = st.columns(2)
            m1.selectbox("Numeric columns", NUM_STRATS, key="cl_num_strat")
            m2.selectbox("Text / category columns", CAT_STRATS, key="cl_cat_strat")

            st.markdown("**3 · Columns**")
            k1, k2 = st.columns(2)
            k1.slider(
                "Drop columns with more than this % missing (100 = never drop)",
                0, 100, 100, key="cl_col_thresh",
            )
            k2.checkbox("Drop constant columns (one single value)", value=False, key="cl_const")

            st.markdown("**4 · Outliers (IQR rule)**")
            ou1, ou2 = st.columns(2)
            ou1.selectbox("What to do with outliers", OUT_METHODS, key="cl_out_method")
            if orig_numeric:
                ou2.multiselect(
                    "Apply to these numeric columns",
                    orig_numeric,
                    default=orig_numeric,
                    key="cl_out_cols",
                )
            else:
                ou2.caption("No numeric columns available.")

            a1, a2 = st.columns(2)
            a1.button("✨ Apply cleaning", key="cl_apply", on_click=_apply_cleaning)
            a2.button(
                "↩ Reset to original",
                key="cl_reset",
                on_click=_reset_cleaning,
                disabled=not is_cleaned,
            )

            msg = st.session_state.get("clean_msg")
            if msg:
                level, text = msg
                {"success": st.success, "error": st.error}.get(level, st.info)(text)

            log = st.session_state.get("clean_log")
            if log and is_cleaned:
                st.markdown("**What was changed**")
                st.markdown(
                    '<div class="clog">'
                    + "".join(f"<div>✅ {html.escape(line)}</div>" for line in log)
                    + "</div>",
                    unsafe_allow_html=True,
                )

            st.markdown("**Current data (first 10 rows)**")
            show_df(df.head(10))

            st.download_button(
                "⬇️ Download data as CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name=f"{uploaded_file.name.rsplit('.', 1)[0]}_{'cleaned' if is_cleaned else 'original'}.csv",
                mime="text/csv",
                key="dl_clean_csv",
            )

        # ---------------- Charts ----------------
        with tab_viz:
            panel("Data visualization", "Choose a column and a chart type to generate the plot.")

            col_options = ["— Select column —"] + list(df.columns)
            chart_options = ["— Select chart type —", "Histogram", "Boxplot", "Countplot", "Bar Chart"]

            c1, c2 = st.columns(2)
            with c1:
                column = st.selectbox("Column", col_options, index=0, key="viz_column")
            with c2:
                chart = st.selectbox("Chart type", chart_options, index=0, key="viz_chart")

            if column == "— Select column —" or chart == "— Select chart type —":
                st.info("Select both a **Column** and a **Chart type** above to display the chart.")
            else:
                try:
                    fig = visualization(df, column, chart)
                    st.pyplot(fig)
                    plt.close(fig)
                except Exception as chart_err:
                    plt.close("all")
                    st.warning(f"This chart can't be drawn for “{column}”: {chart_err}")

                if st.button("➕ Add to notebook", key="add_viz_nb"):
                    item = {"column": column, "chart": chart}
                    if item in st.session_state["nb_plots"]:
                        st.info("This chart is already in your notebook.")
                    else:
                        st.session_state["nb_plots"].append(item)
                        st.success(
                            f"Added {chart} of {column}. "
                            f"{len(st.session_state['nb_plots'])} chart(s) in your notebook."
                        )

        # ---------------- Single column ----------------
        with tab_uni:
            panel("Single-column analysis", "Understand one column in depth.")
            selected_column = st.selectbox("Choose a column", df.columns, key="univariate")
            render_column_profile(df, selected_column)

        # ---------------- Correlations ----------------
        with tab_multi:
            panel("Correlation matrix", "How strongly numeric columns move together (−1 to +1).")

            correlation = multivariate_analysis(df)

            if correlation is not None and isinstance(correlation, pd.DataFrame) and not correlation.empty:
                corr_mat = correlation.apply(pd.to_numeric, errors="coerce")
                vals = corr_mat.values
                n_rows, n_cols = corr_mat.shape

                with st.expander("View correlation table"):
                    show_df(corr_mat.round(2))

                fig, ax = plt.subplots(figsize=(4.8, 4.0))

                try:
                    import seaborn as sns

                    annot_flag = (n_rows * n_cols) <= 225
                    sns.heatmap(
                        corr_mat,
                        annot=annot_flag,
                        fmt=".2f",
                        cmap="coolwarm",
                        vmin=-1.0,
                        vmax=1.0,
                        center=0.0,
                        linewidths=0.4,
                        linecolor="#FFFFFF",
                        cbar_kws={"shrink": 0.75},
                        annot_kws={"size": 6.5 if max(n_rows, n_cols) <= 10 else 5.0},
                        ax=ax,
                    )
                except ImportError:
                    cmap = plt.get_cmap("coolwarm")
                    im = ax.imshow(vals, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="auto")
                    fig.colorbar(im, ax=ax, shrink=0.75)

                    if (n_rows * n_cols) <= 225:
                        font_sz = 6.5 if max(n_rows, n_cols) <= 10 else 5.0
                        for i in range(n_rows):
                            for j in range(n_cols):
                                v = vals[i, j]
                                if pd.notna(v):
                                    txt_color = "#FFFFFF" if abs(v) > 0.55 else INK
                                    ax.text(
                                        j, i, f"{v:.2f}", ha="center", va="center",
                                        fontsize=font_sz, color=txt_color,
                                    )

                    ax.set_xticks(range(n_cols))
                    ax.set_yticks(range(n_rows))
                    ax.set_xticklabels(corr_mat.columns, rotation=45, ha="right", fontsize=7.5)
                    ax.set_yticklabels(corr_mat.index, fontsize=7.5)

                ax.tick_params(axis="both", labelsize=7.5)
                ax.set_title(
                    "Correlation Matrix", fontsize=10.5, fontweight="bold", pad=8, color=INK,
                )
                fig.tight_layout()

                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
                plt.close(fig)
                img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

                st.markdown(
                    f"""
                    <div style="display:flex; justify-content:center; width:100%; margin:0.5rem 0;">
                        <img src="data:image/png;base64,{img_b64}"
                             style="max-width:460px; width:100%; height:auto; border-radius:16px;
                                    border:1px solid #E5E9F2; background:#fff;
                                    box-shadow:0 8px 24px rgba(15,23,42,.06); padding:8px;" />
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            elif correlation is not None:
                show_df(correlation)

            else:
                st.info("Add at least two numeric columns to see correlations.")

        # ---------------- Outliers ----------------
        with tab_out:
            panel("Outlier detection", "Spot extreme values using boxplots and z-score thresholds.")

            if not numeric_columns:
                st.info("No numeric columns available for outlier detection.")
            else:
                z_limit = 3.0
                o1, o2 = st.columns([3, 1], vertical_alignment="bottom")
                with o1:
                    out_col = st.selectbox("Numeric column", numeric_columns, key="outlier_col")
                with o2:
                    add_clicked = st.button("➕ Add to notebook", key="add_outlier_nb")

                if add_clicked:
                    item = {"column": out_col, "chart": "Boxplot"}
                    if item in st.session_state["nb_plots"]:
                        st.session_state["outlier_nb_msg"] = ("info", "This chart is already in your notebook.")
                    else:
                        st.session_state["nb_plots"].append(item)
                        st.session_state["outlier_nb_msg"] = (
                            "success",
                            f"Added Boxplot of {out_col}. "
                            f"{len(st.session_state['nb_plots'])} chart(s) in your notebook.",
                        )

                nb_msg = st.session_state.pop("outlier_nb_msg", None)
                if nb_msg:
                    level, text = nb_msg
                    (st.success if level == "success" else st.info)(text)

                try:
                    raw_out = outlier_detection(df, out_col)
                except TypeError:
                    raw_out = outlier_detection(df, out_col, "IQR")

                out_vals = _extract_outlier_series(df, out_col, raw_out)
                if out_vals.empty:
                    _, z_series = zscores(df, out_col)
                    out_vals = df.loc[z_series[z_series.abs() > z_limit].index, out_col].dropna()

                metric_grid([
                    ("Detected outliers", f"{len(out_vals):,}"),
                    ("Share of column", f"{(len(out_vals) / len(df) * 100):.2f}%" if len(df) else "0.00%"),
                ])

                c_left, c_right = st.columns(2, gap="large")
                with c_left:
                    fig_box = outlier_chart(df, out_col, out_vals)
                    st.pyplot(fig_box)
                    plt.close(fig_box)
                with c_right:
                    fig_z = zscore_chart(df, out_col, out_vals, limit=z_limit)
                    st.pyplot(fig_z)
                    plt.close(fig_z)

        # ---------------- AI Insights ----------------
        with tab_ai:
            panel(
                "AI Insights",
                "Click the button to get key findings and recommendations for your dataset.",
            )

            if st.button("✨ Generate AI insights", key="gen_ai_insights"):
                with st.spinner("Analyzing your dataset..."):
                    try:
                        st.session_state["ai_insights"] = generate_ai_insights(df)
                    except Exception as e:
                        st.session_state.pop("ai_insights", None)
                        st.error(f"AI insights error: {e}")

            report = st.session_state.get("ai_insights")
            if report:
                if isinstance(report, dict):
                    report = report.get("summary") or report.get("answer") or str(report)
                with st.container(border=True):
                    st.markdown("### 📋 Analysis report")
                    st.markdown(str(report))

        # ---------------- Predict ----------------
        with tab_ml:
            panel(
                "Predict",
                "Compare models, see how well they fit, then predict a new value.",
            )

            if len(df.columns) < 2:
                st.info("Need at least two columns to run predictions.")
            else:
                target_col = _infer_target_column(df)
                st.caption(f"Predicting: **{target_col}** (chosen automatically)")

                if st.button("🔮 Predict", key="run_pred_btn"):
                    with st.spinner("Evaluating models..."):
                        try:
                            data_key = (file_signature, st.session_state.get("clean_version", 0))
                            st.session_state["model_result"] = cached_train(df, data_key, target_col)
                            st.session_state["trained_target"] = target_col
                            st.session_state["pred_history"] = []
                        except Exception as e:
                            st.error(f"Model training error: {e}")

                model_res = st.session_state.get("model_result")

                if model_res is not None and st.session_state.get("trained_target") == target_col:
                    is_dict = isinstance(model_res, dict)
                    guide = _recommend_model_and_loss(df, target_col, numeric_columns, missing_pct)

                    best_name = model_res.get("best_model_name", guide["best_model"]) if is_dict else guide["best_model"]
                    prob_type = model_res.get("problem_type", guide["task_type"]) if is_dict else guide["task_type"]
                    raw_results = model_res.get("results") if is_dict else model_res

                    metric_grid([
                        ("Best model", str(best_name), str(prob_type), "text"),
                        ("Recommended loss", guide["primary_loss"], f"Backup: {guide['secondary_loss']}", "text"),
                        ("Why this model", guide["reason"], "", "text"),
                        ("Why this loss", guide["loss_reason"], "", "text"),
                    ])

                    if is_dict and model_res.get("dropped_columns"):
                        st.caption(
                            "Skipped for speed (ID-like or too many unique values): "
                            + ", ".join(map(str, model_res["dropped_columns"]))
                        )

                    if isinstance(raw_results, pd.DataFrame) and not raw_results.empty:
                        names = model_names(raw_results)
                        lcols = loss_columns(raw_results)

                        if names:
                            st.markdown("**Models used**")
                            pills = "".join(f'<span class="badge">{html.escape(n)}</span>' for n in names)
                            st.markdown(f'<div class="colhead">{pills}</div>', unsafe_allow_html=True)

                        if lcols and names:
                            st.markdown("**Loss by model** (lower is better)")
                            chosen_loss = lcols[0]
                            if len(lcols) > 1:
                                chosen_loss = st.selectbox("Error metric", lcols, key="loss_metric_sel")
                            try:
                                fig_loss = loss_chart(raw_results, names, chosen_loss)
                                st.pyplot(fig_loss)
                                plt.close(fig_loss)
                            except Exception:
                                plt.close("all")

                        with st.expander("📋 Full model comparison", expanded=not lcols):
                            show_df(raw_results)
                    elif raw_results is not None:
                        st.markdown("**Model comparison**")
                        st.write(raw_results)

                    # ---------- Predict a new value (single prediction only) ----------
                    if is_dict and "features" in model_res:
                        features = list(model_res["features"])
                        numeric_feats = set(model_res.get("numeric_features", []))
                        is_regression = str(prob_type).lower().startswith("regress")

                        # Result format: only for numeric targets, chosen from the data
                        int_like = False
                        fmt = "Plain number"
                        if is_regression:
                            int_like = is_integer_like(df[target_col])
                            if st.session_state.get("fmt_target") != target_col:
                                st.session_state["value_format"] = default_format(target_col, df[target_col])
                                st.session_state["fmt_target"] = target_col
                            st.selectbox(
                                f"Format of “{target_col}” results",
                                FORMAT_OPTIONS,
                                key="value_format",
                                help=(
                                    "Plain number works for anything (age, marks, temperature…). "
                                    "Pick a money format if this column is an amount, and choose the unit "
                                    "your data is stored in."
                                ),
                            )
                            fmt = st.session_state.get("value_format", "Plain number")

                        def _predict_one(pred):
                            if isinstance(pred, (list, tuple, np.ndarray, pd.Series)):
                                pred = np.ravel(pred)[0]
                            if is_regression:
                                txt, note = format_value(pred, fmt, int_like)
                                return txt, note, float(pred)
                            return str(pred), "", str(pred)

                        def _load_random_row():
                            row = df.sample(1).iloc[0]
                            for f in features:
                                val = row[f]
                                if pd.isna(val):
                                    continue
                                if f in numeric_feats:
                                    st.session_state[f"pred_feat_{f}"] = float(val)
                                else:
                                    st.session_state[f"pred_feat_{f}"] = val.item() if hasattr(val, "item") else val

                        def _reset_inputs():
                            for f in features:
                                st.session_state.pop(f"pred_feat_{f}", None)

                        st.markdown("---")
                        panel("Predict a new value", "Fill in the details, or start from a real row of your data.")

                        b1, b2 = st.columns(2)
                        b1.button("🎲 Load a random row", on_click=_load_random_row, key="btn_random_row")
                        b2.button("↺ Reset to typical values", on_click=_reset_inputs, key="btn_reset_inputs")

                        prediction_input = {}
                        form_cols = st.columns(2)
                        for i, feature in enumerate(features):
                            k = f"pred_feat_{feature}"
                            with form_cols[i % 2]:
                                if feature in numeric_feats:
                                    if k not in st.session_state:
                                        med = pd.to_numeric(df[feature], errors="coerce").median()
                                        st.session_state[k] = 0.0 if pd.isna(med) else float(med)
                                    prediction_input[feature] = st.number_input(str(feature), key=k)
                                else:
                                    options = df[feature].dropna().unique().tolist()
                                    if options:
                                        if k not in st.session_state:
                                            mode = df[feature].mode()
                                            st.session_state[k] = (
                                                mode.iloc[0] if len(mode) and mode.iloc[0] in options else options[0]
                                            )
                                        prediction_input[feature] = st.selectbox(str(feature), options, key=k)
                                    else:
                                        prediction_input[feature] = None

                        if st.button("Predict now", key="predict_now_btn"):
                            try:
                                shown, note, raw_val = _predict_one(
                                    predict_new_record(model_res, prediction_input)
                                )
                                st.session_state.setdefault("pred_history", []).append(
                                    {**prediction_input, f"Predicted {target_col}": shown, "Raw value": raw_val}
                                )
                                st.markdown("**🎯 Prediction result**")
                                metric_grid([(
                                    f"Predicted {target_col}", shown,
                                    f"{note} · Model: {best_name}" if note else f"Model: {best_name}",
                                )])
                            except Exception as e:
                                st.error(f"Prediction error: {e}")

                        history = st.session_state.get("pred_history", [])
                        if history:
                            st.markdown(f"**Prediction history** ({len(history)})")
                            hist_df = pd.DataFrame(history)
                            show_df(hist_df.drop(columns=["Raw value"], errors="ignore").iloc[::-1])
                            st.caption(
                                "This history is included automatically in the notebook "
                                "you download in the 📓 Notebook tab."
                            )
                            st.button(
                                "Clear history",
                                key="clear_hist",
                                on_click=lambda: st.session_state.update(pred_history=[]),
                            )
                else:
                    st.info("Click **Predict** to compare models and unlock predictions for a new value.")

        # ---------------- Notebook ----------------
        with tab_export:
            panel("Export Jupyter notebook", "Download a reproducible notebook containing your selected charts.")

            plots_key = tuple(
                (item["column"], item["chart"])
                for item in st.session_state.get("nb_plots", [])
            )
            st.caption(
                f"Selected charts queued for export: {len(plots_key)}"
                + (" · using cleaned data" if is_cleaned else "")
            )

            
            try:
                data_key = (file_signature, st.session_state.get("clean_version", 0))
                nb_result = make_notebook(df, data_key, plots_key)
                nb_bytes = notebook_payload(nb_result)

                history = st.session_state.get("pred_history", [])
                if history:
                    nb_bytes = add_history_to_notebook(nb_bytes, history)
                    st.caption(f"📌 Includes your {len(history)} saved prediction(s).")

                base_name = uploaded_file.name.rsplit(".", 1)[0]

                st.download_button(
                    "⬇️ Download .ipynb",
                    data=nb_bytes,
                    file_name=f"{base_name}_eda.ipynb",
                    mime="application/x-ipynb+json",
                    key="dl_notebook",
                )
            except Exception as e:
                st.error(f"Could not build the notebook: {e}")

    except Exception as e:
        st.error(f"Something went wrong: {e}")

    # ------------------------------------------------------------------
    # Floating Ask AI popup (outside try/except so tab errors don't hide it)
    # ------------------------------------------------------------------
    with st.popover("💬 Ask AI"):
        chat_ui(df, "pop")

else:
    st.markdown(
        """
        <div class="empty">
            <h2>No dataset loaded yet</h2>
            <p>Upload a CSV or Excel file above to generate summaries, charts, correlations, outlier checks, data cleaning and a downloadable notebook.</p>
        </div>
        <div class="steps">
            <div class="step"><b>1. Upload</b><span>Drop a .csv, .xlsx, or .xls file in the uploader above.</span></div>
            <div class="step"><b>2. Explore &amp; clean</b><span>Inspect your data, then fix missing values, duplicates and outliers.</span></div>
            <div class="step"><b>3. Export</b><span>Save charts into a notebook or download the cleaned CSV.</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="footer">AI Data Analyst · Session-based exploratory | © 2026 Shreenath Pangal. All Rights Reserved.</div>',
    unsafe_allow_html=True,
)