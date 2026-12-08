import plotly.express as px
import streamlit as st

from src.config import COLOR_LEAVE, COLOR_STAY, NAME_COL, TARGET, label, show
from src.ui import page_header, pct, require_data, section, style_fig

page_header(
    "Eksplorasi Data",
    "Pola di dataset 1.470 karyawan: faktor apa saja yang berhubungan dengan resign.",
    crumb="DATA",
)

df = require_data().copy()
df["Status"] = df[TARGET].map({"Ya": "Resign", "Tidak": "Bertahan"})
df["is_resign"] = (df[TARGET] == "Ya").astype(int)
overall = df["is_resign"].mean()


def rate_chart(col: str, title: str, height: int = 250):
    data = (
        df.groupby(col)["is_resign"].agg(["mean", "count"]).reset_index()
        .rename(columns={"mean": "rate", "count": "n_employees"})
    )
    data["category"] = data[col].map(lambda v: show(col, v))
    data = data.sort_values("rate")
    fig = px.bar(data, x="rate", y="category", orientation="h", custom_data=["n_employees"],
                 title=title, color_discrete_sequence=[COLOR_LEAVE])
    fig.update_traces(
        hovertemplate="%{y}<br>Resign: %{x:.1%}<br>Jumlah karyawan: %{customdata[0]}<extra></extra>",
        texttemplate="%{x:.0%}", textposition="outside", cliponaxis=False,
    )
    fig.add_vline(x=overall, line_dash="dot", line_color="gray",
                  annotation_text=f"rata-rata {overall:.0%}", annotation_position="top")
    fig.update_xaxes(tickformat=".0%", title=None, range=[0, data["rate"].max() * 1.3])
    fig.update_yaxes(title=None)
    return style_fig(fig, height)


def chart_card(col, column: str, title: str):
    with col.container(border=True):
        st.plotly_chart(rate_chart(column, title), width="stretch")


def times(a, b):
    return f"{a / b:.1f}×".replace(".", ",")


# ---------------------------------------------------------------------------
# Key findings
# ---------------------------------------------------------------------------
overtime = df.groupby("Sering_Lembur")["is_resign"].mean()
marital = df.groupby("Status_Pernikahan")["is_resign"].mean()
short_tenure = df[df["Lama_Bekerja_Tahun"] <= 2]["is_resign"].mean()
long_tenure = df[df["Lama_Bekerja_Tahun"] > 2]["is_resign"].mean()

c0, c1, c2, c3 = st.columns(4)
c0.metric("Total karyawan", f"{len(df):,}".replace(",", "."), f"{pct(overall)} resign",
          delta_color="off", border=True)
c1.metric("Resign · sering lembur", pct(overtime["Ya"]),
          f"{times(overtime['Ya'], overtime['Tidak'])} dari yang tidak lembur", delta_color="off", border=True)
c2.metric("Resign · masa kerja ≤ 2 tahun", pct(short_tenure),
          f"{times(short_tenure, long_tenure)} dari karyawan lama", delta_color="off", border=True)
c3.metric("Resign · karyawan lajang", pct(marital["Lajang"]),
          f"{times(marital['Lajang'], marital['Menikah'])} dari yang menikah", delta_color="off", border=True)

# ---------------------------------------------------------------------------
# Resignation rate per group
# ---------------------------------------------------------------------------
section("PER KELOMPOK", "Siapa yang paling sering resign?",
        "Persentase karyawan yang resign di tiap kelompok. Garis titik-titik = rata-rata seluruh karyawan.",
        align="left")
a, b = st.columns(2, gap="medium")
chart_card(a, "Sering_Lembur", "Sering lembur?")
chart_card(b, "Status_Pernikahan", "Status pernikahan")
a, b = st.columns(2, gap="medium")
chart_card(a, "Melayani_Pelanggan", "Melayani pelanggan langsung?")
chart_card(b, "Level", "Level jabatan")
a, b = st.columns(2, gap="medium")
chart_card(a, "Kepuasan_Kerja", "Kepuasan kerja")
chart_card(b, "Keseimbangan_Kerja_Hidup", "Keseimbangan kerja-hidup")

# ---------------------------------------------------------------------------
# Stayed vs resigned
# ---------------------------------------------------------------------------
section("PERBANDINGAN", "Bertahan vs resign",
        "Pilih satu faktor untuk melihat sebarannya pada karyawan yang bertahan dan yang resign.",
        align="left")
options = {label(c): c for c in [
    "Gaji_Bulanan_Rp", "Umur", "Lama_Bekerja_Tahun", "Jarak_Rumah_km",
    "Tahun_Sejak_Naik_Gaji_Jabatan", "Jumlah_Tempat_Kerja_Sebelumnya", "Jumlah_Pelatihan_Tahun_Lalu",
]}
with st.container(border=True):
    chosen = st.selectbox("Bandingkan berdasarkan", list(options))
    col = options[chosen]
    fig = px.histogram(
        df, x=col, color="Status", barmode="overlay", histnorm="percent", nbins=30,
        color_discrete_map={"Bertahan": COLOR_STAY, "Resign": COLOR_LEAVE},
        category_orders={"Status": ["Bertahan", "Resign"]}, title=f"Sebaran {chosen.lower()}",
    )
    fig.update_traces(opacity=0.6, marker_line_width=0)
    fig.update_xaxes(title=chosen)
    fig.update_yaxes(title="% karyawan di kelompoknya")
    st.plotly_chart(style_fig(fig, 360), width="stretch")

    med = df.groupby("Status")[col].median()
    fmt = lambda v: show(col, v)
    st.markdown(
        f"Median **{chosen.lower()}**: karyawan bertahan **{fmt(med['Bertahan'])}**, "
        f"karyawan resign **{fmt(med['Resign'])}**."
    )
    if col == "Gaji_Bulanan_Rp":
        st.caption("Gaji juga dipengaruhi level jabatan: staf umumnya Rp 2–4 juta, supervisor lebih tinggi.")

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
section("DATASET", "Lihat datanya langsung",
        "Data IBM HR Analytics Employee Attrition (Kaggle) yang disesuaikan dengan kondisi UMKM "
        "Indonesia. Nama karyawan fiktif, hanya untuk memudahkan membaca.",
        align="left")
search = st.text_input("Cari nama karyawan", placeholder="contoh: Rani")
view = df.drop(columns=["Status", "is_resign"])
if search:
    view = view[view[NAME_COL].str.contains(search, case=False)]
st.dataframe(view, width="stretch", hide_index=True, height=360)
st.caption(f"Menampilkan {len(view):,} dari {len(df):,} karyawan.".replace(",", "."))
