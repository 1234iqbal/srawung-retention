"""Landing-page style home page."""
import streamlit as st

from src.config import METRICS_PATH
from src.ui import cards, get_metrics, html, pct, require_data, section, steps


# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
html(
    """
<div class="sr-hero">
  <div class="sr-eyebrow">SRAWUNG RETENTION · GRATIS UNTUK UKM</div>
  <h1>Ketahui siapa yang berisiko resign,<br><span>sebelum mereka resign.</span></h1>
  <p>Srawung Retention membantu owner UKM retail &amp; F&amp;B memprediksi risiko resign
  karyawan, memahami penyebabnya, dan mengambil tindakan lebih awal.</p>
  <div class="sr-cta-row">
    <a class="sr-btn sr-btn-primary" href="prediksi_individu" target="_self">Coba prediksi sekarang →</a>
    <a class="sr-btn sr-btn-ghost" href="#cara-kerja">Lihat cara kerja</a>
  </div>
</div>
"""
)

# ---------------------------------------------------------------------------
# Key numbers
# ---------------------------------------------------------------------------
df = require_data()
total = len(df)
resign = int((df["Resign"] == "Ya").sum())
recall = "–"
if METRICS_PATH.exists():
    m = get_metrics()
    recall = pct(m["models"][m["best_model"]]["test"]["recall"], 0)

stats = [
    (f"{total:,}".replace(",", "."), "data karyawan dipelajari"),
    (pct(resign / total), "karyawan di data akhirnya resign"),
    (recall, "karyawan resign berhasil terdeteksi"),
    ("4", "model machine learning dibandingkan"),
]
with st.container(border=True):
    for col, (value, label) in zip(st.columns(4), stats):
        col.markdown(
            f"<div class='sr-stat'><div class='sr-stat-value'>{value}</div>"
            f"<div class='sr-stat-label'>{label}</div></div>",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# The problem
# ---------------------------------------------------------------------------
section(
    "MASALAHNYA",
    "Karyawan keluar, owner yang rugi",
    "Di UKM retail dan F&B, pergantian karyawan terjadi terus-menerus dan biayanya sering tidak terlihat.",
)
cards(
    [
        ("🚪", "Keluar mendadak", "Karyawan pamit tanpa tanda-tanda, operasional outlet langsung terganggu."),
        ("💸", "Rekrut ulang itu mahal", "Waktu, biaya, dan tenaga habis untuk merekrut dan melatih orang baru dari awal."),
        ("⏰", "Terlambat sadar", "Owner biasanya baru tahu ada masalah setelah karyawannya mengundurkan diri."),
    ],
    3,
)

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
section(
    "FITUR",
    "Satu alat untuk menjaga tim tetap utuh",
    "Sistem belajar dari pola karyawan yang pernah resign dan yang bertahan.",
)
cards(
    [
        ("🎯", "Skor risiko", "Setiap karyawan mendapat skor risiko resign 0–100% dengan label rendah, sedang, atau tinggi."),
        ("🔍", "Faktor penyebab", "Tahu apa yang paling membuat karyawan berisiko: lembur, gaji, kepuasan kerja, dan lainnya."),
        ("💡", "Saran tindakan", "Rekomendasi konkret yang bisa langsung dilakukan untuk mempertahankan karyawan."),
        ("📁", "Cek satu tim sekaligus", "Upload data karyawan dalam CSV, dapatkan daftar yang paling perlu diperhatikan."),
    ],
    4,
)

# ---------------------------------------------------------------------------
# How it works
# ---------------------------------------------------------------------------
section(
    "CARA KERJA",
    "Dari data ke tindakan, dalam 4 langkah",
    "Metode yang dipakai adalah Learning (machine learning), dengan model yang dipilih dari 4 kandidat.",
    anchor="cara-kerja",
)
STEPS = [
    ("Belajar dari data", "1.470 data karyawan dari Kaggle dipelajari polanya."),
    ("Pilih model terbaik", "Logistic Regression, Decision Tree, Random Forest, dan MLP dibandingkan."),
    ("Prediksi karyawan", "Isi form singkat atau upload CSV data karyawan."),
    ("Ambil tindakan", "Lihat faktor penyebab dan saran untuk mencegah resign."),
]
steps(STEPS, 4)

# ---------------------------------------------------------------------------
# Explore
# ---------------------------------------------------------------------------
section("JELAJAHI", "Lihat lebih dalam")
links = [
    ("Eksplorasi Data", "Pola resign berdasarkan lembur, jabatan, gaji, dan lainnya.", "eksplorasi"),
    ("Evaluasi Model", "Hasil ujian model, perbandingan 4 model, dan faktor paling berpengaruh.", "evaluasi"),
    ("Tentang", "Metode, referensi, serta batasan dan etika penggunaan.", "tentang"),
]
cards([("", title, f"{desc}<br><a href='{path}' target='_self' style='display:inline-block;margin-top:.8rem'>Buka {title.lower()} →</a>")
       for title, desc, path in links], 3)

# ---------------------------------------------------------------------------
# Call to action
# ---------------------------------------------------------------------------
html(
    """
<div class="sr-cta">
  <h2>Siap menjaga karyawanmu tetap bertahan?</h2>
  <p>Gratis, tanpa daftar akun. Coba dengan contoh karyawan atau data timmu sendiri.</p>
  <a class="sr-btn" href="prediksi_individu" target="_self">Mulai prediksi →</a>
</div>
"""
)
