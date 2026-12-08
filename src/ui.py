"""
Helpers for the website pages: load data/model (with caching) and
reusable display formatting.
"""
import json

import joblib
import plotly.graph_objects as go
import streamlit as st

from src import prepare_data
from src.config import DATA_PATH, KAGGLE_URL, METRICS_PATH, MODEL_PATH, RAW_DATA_PATH, RISK_LEVELS
from src.data import load_data


@st.cache_data
def get_data():
    return load_data()


@st.cache_resource
def get_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_metrics():
    return json.loads(METRICS_PATH.read_text())


def require_data():
    """Stop the page with instructions if the dataset is missing."""
    if not DATA_PATH.exists() and RAW_DATA_PATH.exists():
        prepare_data.main()  # build the Indonesian version from the Kaggle file
    if not DATA_PATH.exists():
        st.warning(
            "**Dataset belum ada.** Download dataset *IBM HR Analytics Employee "
            f"Attrition* dari [Kaggle]({KAGGLE_URL}), lalu simpan file "
            "`WA_Fn-UseC_-HR-Employee-Attrition.csv` ke folder `data/`."
        )
        st.stop()
    return get_data()


def require_model():
    """Stop the page with instructions if the model has not been trained."""
    require_data()
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        st.warning(
            "**Model belum dilatih.** Jalankan perintah ini di terminal, "
            "dari folder project:\n\n```\npython -m src.train\n```"
        )
        st.stop()
    return get_bundle(), get_metrics()


# ---------------------------------------------------------------------------
# Display components
# ---------------------------------------------------------------------------
CSS = """
<style>
/* Page background: white with a soft turquoise gradient, like srawungai.com */
[data-testid="stAppViewContainer"] {
  background: linear-gradient(180deg, #ffffff 0%, #ffffff 35%, #eef9fb 100%);
}
[data-testid="stHeader"] { background: transparent; }

.sr-hero {
  background: linear-gradient(160deg, #ffffff 0%, #f0fafc 45%, #d6f1f6 100%);
  border: 1px solid #d9eef2; border-radius: 1.5rem; padding: 3rem 2.6rem; margin-bottom: 1.4rem;
  text-align: center;
}
.sr-hero .sr-eyebrow {
  display: inline-block; color: #0082a3; background: #e6f7fa; border-radius: 999px;
  padding: .3rem .9rem; font-weight: 600; letter-spacing: .08em; font-size: .75rem;
}
.sr-hero h1 { color: #002229; font-size: 2.6rem; font-weight: 700; line-height: 1.15; margin: .9rem 0 .7rem; padding: 0; }
.sr-hero h1 span { color: #00a3bc; }
.sr-hero p { color: #3d5a60; font-size: 1.08rem; font-weight: 300; max-width: 44rem; margin: 0 auto; }

.sr-pagehead {
  background: linear-gradient(120deg, #ffffff 0%, #eef9fb 60%, #d6f1f6 100%);
  border: 1px solid #d9eef2; border-radius: 1.25rem; padding: 1.9rem 2.2rem; margin-bottom: 1.6rem;
}
.sr-pagehead .sr-crumb { color: #00a3bc; font-weight: 600; font-size: .78rem; letter-spacing: .1em; }
.sr-pagehead h1 { font-size: 2.1rem; font-weight: 700; margin: .3rem 0 .4rem; padding: 0; color: #002229; }
.sr-pagehead p { color: #3d5a60; font-weight: 300; margin: 0; max-width: 46rem; }

.sr-step {
  border: 1px solid #d9eef2; border-radius: 1rem; padding: 1.2rem 1.25rem; background: #fff; height: 100%;
}
.sr-step .sr-num {
  display: inline-block; width: 1.9rem; height: 1.9rem; line-height: 1.9rem; text-align: center;
  border-radius: 50%; background: #e6f7fa; color: #0082a3; font-weight: 700; font-size: .9rem;
}
.sr-step h4 { margin: .7rem 0 .3rem; padding: 0; font-size: 1.05rem; font-weight: 600; }
.sr-step p { color: #557178; font-size: .93rem; margin: 0; }

.sr-risk {
  border-radius: 1rem; padding: 1rem 1.2rem; border: 1px solid #d9eef2; background: #fff;
  border-left-width: 6px; text-align: center;
}
.sr-risk .sr-risk-label { font-size: 1.35rem; font-weight: 700; }
.sr-risk .sr-risk-note { color: #557178; font-size: .85rem; margin-top: .2rem; }

.sr-factor {
  border: 1px solid #d9eef2; border-radius: 1rem; padding: .9rem 1.05rem; margin-bottom: .65rem; background: #fff;
}
.sr-factor .sr-factor-top { display: flex; justify-content: space-between; gap: 1rem; font-weight: 600; }
.sr-factor .sr-share { color: #0082a3; white-space: nowrap; }
.sr-factor .sr-bar { height: 6px; border-radius: 3px; background: #e6f7fa; margin: .45rem 0 .5rem; }
.sr-factor .sr-bar > div { height: 6px; border-radius: 3px; background: #00a3bc; }
.sr-factor .sr-value { color: #557178; font-size: .9rem; }
.sr-factor .sr-tip { color: #2b4449; font-size: .92rem; margin-top: .35rem; }

/* ---------- Landing-page style layout ---------- */
[data-testid="stMainBlockContainer"] { max-width: 1180px; padding-top: 4.5rem; }
[data-testid="stSidebarCollapsedControl"], [data-testid="stSidebar"] { display: none; }
[data-testid="stHeader"] {
  background: rgba(255,255,255,0.85); backdrop-filter: blur(8px);
  border-bottom: 1px solid #e3f2f5;
}

.sr-hero .sr-cta-row { margin-top: 1.6rem; display: flex; gap: .8rem; justify-content: center; flex-wrap: wrap; }
a.sr-btn {
  display: inline-block; padding: .75rem 1.5rem; border-radius: .6rem; font-weight: 600;
  text-decoration: none !important; transition: transform .15s ease, box-shadow .15s ease;
}
a.sr-btn:hover { transform: translateY(-1px); box-shadow: 0 6px 18px rgba(0,130,163,.18); }
a.sr-btn-primary { background: #00a3bc; color: #fff !important; }
a.sr-btn-ghost { background: #fff; color: #00718a !important; border: 1px solid #bfe6ee; }

.sr-section { text-align: center; margin: 3.2rem 0 1.6rem; }
.sr-section .sr-kicker { color: #00a3bc; font-weight: 600; letter-spacing: .1em; font-size: .78rem; }
.sr-section h2 { font-size: 2rem; font-weight: 700; margin: .35rem 0 .5rem; padding: 0; color: #002229; }
.sr-section p { color: #557178; font-weight: 300; max-width: 40rem; margin: 0 auto; }

.sr-card {
  border: 1px solid #d9eef2; border-radius: 1.1rem; padding: 1.4rem 1.4rem 1.3rem; background: #fff; height: 100%;
  box-shadow: 0 1px 2px rgba(0,34,41,.04);
}
.sr-card .sr-card-icon {
  width: 2.8rem; height: 2.8rem; border-radius: .8rem; background: #e6f7fa; display: flex;
  align-items: center; justify-content: center; font-size: 1.35rem; margin-bottom: .9rem;
}
.sr-card h4 { margin: 0 0 .35rem; padding: 0; font-size: 1.08rem; font-weight: 600; color: #002229; }
.sr-card p { color: #557178; font-size: .94rem; margin: 0; }

.sr-stat { text-align: center; padding: 1.3rem .5rem; }
.sr-stat .sr-stat-value { font-size: 2.4rem; font-weight: 700; color: #00a3bc; line-height: 1.1; }
.sr-stat .sr-stat-label { color: #557178; font-size: .92rem; margin-top: .3rem; }

.sr-cta {
  margin: 3.5rem 0 1rem; border-radius: 1.5rem; padding: 2.8rem 2rem; text-align: center;
  background: linear-gradient(135deg, #00a3bc 0%, #00718a 100%); color: #fff;
}
.sr-cta h2 { color: #fff; font-size: 1.9rem; margin: 0 0 .5rem; padding: 0; }
.sr-cta p { color: #d9f4f8; margin: 0 0 1.4rem; font-weight: 300; }
.sr-cta a.sr-btn { background: #fff; color: #00718a !important; }

/* Hide the "Press Enter to submit form" text that covers the input */
[data-testid="InputInstructions"] { display: none !important; }

/* Hide Streamlit's toolbar (Fork / GitHub buttons on Streamlit Cloud, and the ⋮ menu) */
[data-testid="stToolbarActions"], [data-testid="stMainMenu"] { display: none !important; }

/* Full-width footer */
[data-testid="stMainBlockContainer"] { padding-bottom: 0 !important; }
.sr-footer {
  margin: 4rem calc(50% - 50vw) 0;
  width: 100vw; background: #002229; color: #a9c4c9;
}
[data-testid="stMain"] { overflow-x: hidden; }

/* Card grid: all cards in a row automatically get equal height */
.sr-grid { display: grid; gap: 1.1rem; align-items: stretch; margin-bottom: 1rem; }
.sr-grid > .sr-card, .sr-grid > .sr-step { height: 100%; box-sizing: border-box; margin: 0; }
@media (max-width: 900px) { .sr-grid { grid-template-columns: 1fr 1fr !important; } }
@media (max-width: 560px) { .sr-grid { grid-template-columns: 1fr !important; } }
.sr-footer .sr-foot-inner {
  max-width: 1180px; margin: 0 auto; padding: 3rem 1rem 1.6rem;
  display: grid; grid-template-columns: 1.6fr 1fr 1fr 1.2fr; gap: 2rem;
}
.sr-footer img { height: 34px; margin-bottom: .9rem; }
.sr-footer h5 { color: #fff; font-size: .95rem; font-weight: 600; margin: 0 0 .8rem; padding: 0; }
.sr-footer p { font-size: .9rem; margin: 0 0 .45rem; color: #a9c4c9; }
.sr-footer a { color: #a9c4c9 !important; text-decoration: none !important; }
.sr-footer a:hover { color: #5fd4e6 !important; }
.sr-footer .sr-foot-bottom {
  border-top: 1px solid #12404a; max-width: 1180px; margin: 0 auto; padding: 1.1rem 1rem 1.4rem;
  display: flex; justify-content: space-between; flex-wrap: wrap; gap: .5rem; font-size: .82rem; color: #7fa2a9;
}
@media (max-width: 800px) { .sr-footer .sr-foot-inner { grid-template-columns: 1fr 1fr; } }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def footer():
    """Website footer: brand, menu, data source, and copyright."""
    st.markdown(
        """
<div class="sr-footer">
  <div class="sr-foot-inner">
    <div>
      <img src="/app/static/logo_white.png" alt="SrawungAI">
      <p>Srawung Retention membantu UMKM retail &amp; F&amp;B mengetahui karyawan yang
      berisiko resign, sebelum mereka resign.</p>
    </div>
    <div>
      <h5>Menu</h5>
      <p><a href="./" target="_self">Beranda</a></p>
      <p><a href="prediksi_individu" target="_self">Prediksi</a></p>
      <p><a href="prediksi_massal" target="_self">Prediksi Massal</a></p>
      <p><a href="eksplorasi" target="_self">Eksplorasi Data</a></p>
    </div>
    <div>
      <h5>Sistem</h5>
      <p><a href="evaluasi" target="_self">Evaluasi Model</a></p>
      <p><a href="tentang" target="_self">Metode &amp; Referensi</a></p>
      <p><a href="https://www.srawungai.com" target="_blank">srawungai.com</a></p>
    </div>
    <div>
      <h5>Sumber data</h5>
      <p>IBM HR Analytics Employee Attrition (Kaggle), diterjemahkan dan disesuaikan
      untuk konteks UMKM Indonesia.</p>
    </div>
  </div>
  <div class="sr-foot-bottom">
    <span>© 2026 SrawungAI · Srawung Retention</span>
    <span>Dibuat dengan machine learning · scikit-learn &amp; Streamlit</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def html(markup: str):
    st.markdown(markup, unsafe_allow_html=True)


def section(kicker: str, title: str, desc: str = "", anchor: str = "", align: str = "center"):
    """Page section heading: small label, large title, description."""
    anchor_attr = f" id='{anchor}'" if anchor else ""
    style = "" if align == "center" else " style='text-align:left;margin-top:2.4rem'"
    desc_html = f"<p style='margin:{'0 auto' if align == 'center' else '0'}'>{desc}</p>" if desc else ""
    html(f"<div class='sr-section'{anchor_attr}{style}><div class='sr-kicker'>{kicker}</div>"
         f"<h2>{title}</h2>{desc_html}</div>")


def _grid(blocks, n_cols: int):
    html(f"<div class='sr-grid' style='grid-template-columns:repeat({n_cols},minmax(0,1fr))'>"
         + "".join(blocks) + "</div>")


def cards(items, n_cols: int, min_h: int = 0):
    """Row of cards (icon, title, body) in one grid, with equal card heights."""
    blocks = []
    for icon, title, desc in items:
        icon_html = f"<div class='sr-card-icon'>{icon}</div>" if icon else ""
        blocks.append(f"<div class='sr-card'>{icon_html}<h4>{title}</h4><p>{desc}</p></div>")
    _grid(blocks, n_cols)


def steps(items, n_cols: int):
    """Numbered steps (title, body) in one grid."""
    _grid([f"<div class='sr-step'><span class='sr-num'>{i}</span><h4>{t}</h4><p>{d}</p></div>"
           for i, (t, d) in enumerate(items, 1)], n_cols)


def page_header(title: str, subtitle: str = "", crumb: str = "SRAWUNG RETENTION"):
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(
        f"<div class='sr-pagehead'><div class='sr-crumb'>{crumb}</div><h1>{title}</h1>{sub}</div>",
        unsafe_allow_html=True,
    )


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%".replace(".", ",")


def risk_badge(level: str) -> str:
    info = RISK_LEVELS[level]
    return f"{info['icon']} **Risiko {level}**"


def style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
    """Uniform chart style: thin gridlines, no excessive decoration."""
    has_legend = any(t.showlegend is not False for t in fig.data) and len(fig.data) > 1
    fig.update_layout(
        height=height,
        # Title at the very top, legend below it (no overlap)
        margin=dict(l=10, r=10, t=80 if has_legend else 44, b=10),
        title=dict(y=0.98, yanchor="top", yref="container", x=0, xanchor="left"),
        hoverlabel=dict(namelength=-1),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        bargap=0.35,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", zeroline=False)
    return fig
