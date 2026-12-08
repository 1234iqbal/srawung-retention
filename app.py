"""
Srawung Retention: employee resignation risk prediction system.

Run with:
    ./run.sh
"""
import streamlit as st

from src.ui import footer, inject_css

st.set_page_config(
    page_title="Srawung Retention",
    page_icon="static/icon.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)

pages = [
    st.Page("views/home.py", title="Beranda", default=True),
    st.Page("views/predict.py", title="Prediksi", url_path="prediksi_individu"),
    st.Page("views/batch_predict.py", title="Prediksi Massal", url_path="prediksi_massal"),
    st.Page("views/explore.py", title="Eksplorasi Data", url_path="eksplorasi"),
    st.Page("views/evaluation.py", title="Evaluasi Model", url_path="evaluasi"),
    st.Page("views/about.py", title="Tentang", url_path="tentang"),
]

st.logo("static/logo.png", size="large")
inject_css()

# Menu in the top navbar (not the sidebar)
st.navigation(pages, position="top").run()
footer()
