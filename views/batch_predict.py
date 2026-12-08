import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import FEATURES, ID_COL, NAME_COL, RISK_LEVELS, TARGET, show
from src.data import prepare_upload
from src.explain import risk_level
from src.ui import get_data, page_header, require_model, section, style_fig

page_header(
    "Prediksi Massal",
    "Upload data banyak karyawan sekaligus, lalu lihat siapa yang paling perlu diperhatikan.",
    crumb="PREDIKSI",
)

bundle, _ = require_model()  # also ensures the dataset exists
pipeline = bundle["pipeline"]
data = get_data()

# Template: same columns as the dataset, salary in Rupiah
TEMPLATE = pd.DataFrame([
    ["Rina Lestari", 23, "Lajang", 12, "Ya", "Staf", 2_600_000, "Ya", 1, 1, 3, 0, 2, 2, 2, 2],
    ["Budi Santoso", 31, "Menikah", 4, "Ya", "Staf", 3_200_000, "Tidak", 4, 1, 1, 2, 3, 3, 3, 3],
    ["Siti Rahayu", 27, "Lajang", 8, "Tidak", "Staf", 3_000_000, "Ya", 2, 2, 2, 1, 2, 3, 2, 3],
    ["Agus Wibowo", 36, "Menikah", 3, "Tidak", "Supervisor", 6_000_000, "Tidak", 8, 2, 1, 3, 4, 3, 3, 3],
    ["Dewi Kusuma", 29, "Cerai", 15, "Ya", "Senior", 4_000_000, "Ya", 3, 3, 2, 1, 1, 2, 2, 2],
], columns=["Nama_Karyawan", "Umur", "Status_Pernikahan", "Jarak_Rumah_km", "Melayani_Pelanggan",
            "Level", "Gaji_Bulanan_Rp", "Sering_Lembur", "Lama_Bekerja_Tahun", "Tahun_Sejak_Naik_Gaji_Jabatan",
            "Jumlah_Tempat_Kerja_Sebelumnya", "Jumlah_Pelatihan_Tahun_Lalu", "Kepuasan_Kerja",
            "Kepuasan_Lingkungan_Kerja", "Keseimbangan_Kerja_Hidup", "Keterlibatan_Kerja"])

# ---------------------------------------------------------------------------
# Step 1: data
# ---------------------------------------------------------------------------
left, right = st.columns([3, 2], gap="large")
with right:
    with st.container(border=True):
        st.markdown("**📄 Format file CSV**")
        st.markdown(
            """
- Satu baris = satu karyawan
- Kolom sama dengan template: `Nama_Karyawan`, `Umur`, `Sering_Lembur`, `Gaji_Bulanan_Rp`, dst.
- `Level`: Staf / Senior / Supervisor
- Kolom `Ya/Tidak` dan skala `1–4` seperti di form Prediksi
- `Gaji_Bulanan_Rp`: gaji per bulan dalam **Rupiah**, misalnya 2500000
- Kolom yang tidak ada diisi otomatis dengan nilai umum
"""
        )
        st.download_button("⬇️ Download template CSV", TEMPLATE.to_csv(index=False).encode("utf-8"),
                           "template_srawung_retention.csv", "text/csv", width="stretch")
with left:
    with st.container(border=True):
        source = st.radio(
            "Sumber data",
            ["Upload file CSV", "Pakai contoh: 100 karyawan dari dataset", "Pakai template contoh (5 karyawan)"],
        )
        if source.startswith("Upload"):
            file = st.file_uploader("Upload CSV data karyawan", type="csv")
            if file is None:
                st.info("Upload file CSV, atau pilih data contoh untuk mencoba.")
                st.stop()
            try:
                raw = pd.read_csv(file)
            except Exception as e:  # corrupt file / not a CSV
                st.error(f"File tidak bisa dibaca sebagai CSV: {e}")
                st.stop()
        elif source.startswith("Pakai contoh"):
            raw = data.drop(columns=[TARGET, ID_COL]).sample(100, random_state=7).reset_index(drop=True)
        else:
            raw = TEMPLATE.copy()

if raw.empty:
    st.error("File tidak berisi data.")
    st.stop()

known = [c for c in FEATURES if c in raw.columns]
if not known:
    st.error("Tidak ada kolom yang dikenali. Pastikan nama kolom sama dengan template.")
    st.stop()

X, filled = prepare_upload(raw, bundle["defaults"])
if filled:
    st.caption(f"ℹ️ Kolom yang tidak ada dan diisi otomatis: {', '.join(filled)}")

names = raw[NAME_COL].astype(str) if NAME_COL in raw else pd.Series(
    [f"Karyawan {i + 1}" for i in range(len(raw))]
)
prob = pipeline.predict_proba(X)[:, 1]
result = pd.DataFrame({
    "Nama": names.values,
    "Skor risiko": prob,
    "Tingkat": [risk_level(p) for p in prob],
    "Level": X["Level"].map(lambda v: show("Level", v)).values,
    "Lembur": X["Sering_Lembur"].values,
    "Gaji": X["Gaji_Bulanan_Rp"].map(lambda v: show("Gaji_Bulanan_Rp", v)).values,
    "Lama kerja (th)": X["Lama_Bekerja_Tahun"].astype(int).values,
    "Kepuasan kerja": X["Kepuasan_Kerja"].map(lambda v: show("Kepuasan_Kerja", v)).values,
})
result["Tingkat risiko"] = result["Tingkat"].map(lambda l: f"{RISK_LEVELS[l]['icon']} {l}")
result = result.sort_values("Skor risiko", ascending=False).reset_index(drop=True)

# ---------------------------------------------------------------------------
# Step 2: summary
# ---------------------------------------------------------------------------
section("HASIL", "Ringkasan tim", align="left")
counts = result["Tingkat"].value_counts()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total karyawan", len(result), border=True)
for col, lvl in zip([c2, c3, c4], ["Tinggi", "Sedang", "Rendah"]):
    col.metric(f"{RISK_LEVELS[lvl]['icon']} Risiko {lvl}", int(counts.get(lvl, 0)), border=True)

by_level = result.groupby("Level")["Skor risiko"].mean().sort_values().reset_index()
if len(by_level) > 1:
    with st.container(border=True):
        fig = px.bar(by_level, x="Skor risiko", y="Level", orientation="h",
                     title="Rata-rata skor risiko per level jabatan", color_discrete_sequence=["#f47230"])
        fig.update_traces(hovertemplate="%{y}<br>Rata-rata risiko: %{x:.0%}<extra></extra>",
                          texttemplate="%{x:.0%}", textposition="outside", cliponaxis=False)
        fig.update_xaxes(tickformat=".0%", title=None, range=[0, min(1, by_level["Skor risiko"].max() * 1.3)])
        fig.update_yaxes(title=None)
        st.plotly_chart(style_fig(fig, 90 + 40 * len(by_level)), width="stretch")

# ---------------------------------------------------------------------------
# Step 3: employee list
# ---------------------------------------------------------------------------
section("DAFTAR", "Karyawan yang perlu diperhatikan", "Diurutkan dari risiko tertinggi.", align="left")
f1, f2 = st.columns([2, 3])
levels = f1.multiselect("Tingkat risiko", ["Tinggi", "Sedang", "Rendah"], default=["Tinggi", "Sedang", "Rendah"])
search = f2.text_input("Cari nama", placeholder="contoh: Rina")
view = result[result["Tingkat"].isin(levels)]
if search:
    view = view[view["Nama"].str.contains(search, case=False)]

st.dataframe(
    view.drop(columns=["Tingkat"])[["Nama", "Tingkat risiko", "Skor risiko", "Level", "Lembur",
                                    "Gaji", "Lama kerja (th)", "Kepuasan kerja"]],
    width="stretch", hide_index=True,
    column_config={"Skor risiko": st.column_config.ProgressColumn(
        "Skor risiko", format="percent", min_value=0, max_value=1)},
)

download = view.drop(columns=["Tingkat risiko"]).copy()
download["Skor risiko"] = (download["Skor risiko"] * 100).round(1)
st.download_button("⬇️ Download hasil (CSV)", download.to_csv(index=False).encode("utf-8"),
                   "hasil_prediksi_resign.csv", "text/csv")
st.caption(
    "⚠️ Data yang di-upload hanya diproses sementara dan tidak disimpan. "
    "Hasil prediksi adalah alat bantu untuk mempertahankan karyawan, bukan dasar pemberhentian."
)
