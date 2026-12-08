import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    FEATURES,
    LEVEL_SCALE,
    RISK_HIGH,
    RISK_LEVELS,
    RISK_MEDIUM,
    SCALE_4,
    WLB_SCALE,
    label,
    show,
)
from src.explain import risk_level, top_factors
from src.ui import page_header, pct, require_model

page_header(
    "Prediksi Individu",
    "Isi data satu karyawan untuk melihat risiko resign, penyebabnya, dan saran tindakannya.",
)

bundle, metrics = require_model()
pipeline = bundle["pipeline"]

# ---------------------------------------------------------------------------
# Example employees for the demo
# ---------------------------------------------------------------------------
EXAMPLES = {
    "high_risk": dict(
        Umur=22, Status_Pernikahan="Lajang", Jarak_Rumah_km=18, Level=1,
        Melayani_Pelanggan="Ya", Sering_Lembur="Ya", Gaji_Bulanan_Rp=2_300_000,
        Lama_Bekerja_Tahun=1, Tahun_Sejak_Naik_Gaji_Jabatan=1, Jumlah_Tempat_Kerja_Sebelumnya=4,
        Jumlah_Pelatihan_Tahun_Lalu=0, Kepuasan_Kerja=1, Kepuasan_Lingkungan_Kerja=1,
        Keseimbangan_Kerja_Hidup=1, Keterlibatan_Kerja=2,
    ),
    "low_risk": dict(
        Umur=35, Status_Pernikahan="Menikah", Jarak_Rumah_km=3, Level=3,
        Melayani_Pelanggan="Tidak", Sering_Lembur="Tidak", Gaji_Bulanan_Rp=6_000_000,
        Lama_Bekerja_Tahun=7, Tahun_Sejak_Naik_Gaji_Jabatan=1, Jumlah_Tempat_Kerja_Sebelumnya=1,
        Jumlah_Pelatihan_Tahun_Lalu=3, Kepuasan_Kerja=4, Kepuasan_Lingkungan_Kerja=3,
        Keseimbangan_Kerja_Hidup=3, Keterlibatan_Kerja=3,
    ),
}


def rupiah(value: int) -> str:
    """3500000 -> '3.500.000'"""
    return f"{int(value):,}".replace(",", ".")


def parse_rupiah(text: str) -> int:
    """'Rp 3.500.000' / '3500000' / '3.500.000,00' -> 3500000 (0 if empty)."""
    text = re.sub(r"[,.]\d{1,2}\s*$", "", str(text).strip())  # drop cents: ",00"
    digits = re.sub(r"\D", "", text)
    return int(digits) if digits else 0


def tidy_salary():
    """On submit: tidy the salary text into 3.500.000."""
    salary = parse_rupiah(st.session_state.get("salary_text", ""))
    if salary:
        st.session_state["salary_text"] = rupiah(salary)


def set_form(values: dict):
    """Fill the form. Salary is shown as text with thousands separators."""
    values = dict(values)
    st.session_state["salary_text"] = rupiah(values.pop("Gaji_Bulanan_Rp"))
    st.session_state.update(values)


# Initial form values: the typical employee in the dataset
if "form_init_v5" not in st.session_state:
    set_form({key: int(val) if isinstance(val, float) else val
              for key, val in bundle["defaults"].items() if key in EXAMPLES["low_risk"]})
    st.session_state["form_init_v5"] = True


def load_example(name: str):
    set_form(EXAMPLES[name])
    st.session_state.pop("result", None)


e1, e2, _ = st.columns([1, 1, 2])
e1.button("Isi contoh: risiko tinggi", on_click=load_example, args=("high_risk",), width="stretch")
e2.button("Isi contoh: risiko rendah", on_click=load_example, args=("low_risk",), width="stretch")


def select(col, feature, options, fmt=str):
    return col.selectbox(label(feature), options, key=feature, format_func=fmt)


# ---------------------------------------------------------------------------
# Form
# ---------------------------------------------------------------------------
with st.form("employee_form"):
    st.markdown("**👤 Data pribadi**")
    a, b, c, d = st.columns(4)
    a.number_input(label("Umur"), 17, 60, key="Umur")
    select(b, "Status_Pernikahan", ["Lajang", "Menikah", "Cerai"])
    c.number_input(label("Jarak_Rumah_km"), 0, 50, key="Jarak_Rumah_km")
    d.number_input(label("Jumlah_Tempat_Kerja_Sebelumnya"), 0, 15, key="Jumlah_Tempat_Kerja_Sebelumnya")

    st.markdown("**💼 Pekerjaan**")
    a, b, c = st.columns(3)
    select(a, "Level", list(LEVEL_SCALE), LEVEL_SCALE.get)
    select(b, "Melayani_Pelanggan", ["Ya", "Tidak"],
           lambda v: "Ya (kasir, pelayan, SPG, sales, dll.)" if v == "Ya" else "Tidak (dapur, gudang, admin, dll.)")
    select(c, "Sering_Lembur", ["Ya", "Tidak"])

    a, b, c, d = st.columns(4)
    a.text_input("Gaji bulanan (Rp)", key="salary_text", placeholder="contoh: 3.500.000",
                 help="Gaji pokok + tunjangan tetap per bulan, dalam Rupiah.")
    b.number_input(label("Lama_Bekerja_Tahun"), 0, 40, key="Lama_Bekerja_Tahun")
    c.number_input(label("Tahun_Sejak_Naik_Gaji_Jabatan"), 0, 20, key="Tahun_Sejak_Naik_Gaji_Jabatan")
    d.number_input(label("Jumlah_Pelatihan_Tahun_Lalu"), 0, 10, key="Jumlah_Pelatihan_Tahun_Lalu")

    st.markdown("**😊 Kepuasan & keterlibatan**")
    a, b, c, d = st.columns(4)
    select(a, "Kepuasan_Kerja", list(SCALE_4), SCALE_4.get)
    select(b, "Kepuasan_Lingkungan_Kerja", list(SCALE_4), SCALE_4.get)
    select(c, "Keseimbangan_Kerja_Hidup", list(WLB_SCALE), WLB_SCALE.get)
    select(d, "Keterlibatan_Kerja", list(SCALE_4), SCALE_4.get)

    submitted = st.form_submit_button("🔍 Prediksi risiko resign", type="primary", width="stretch",
                                      on_click=tidy_salary)

if submitted:
    ss = st.session_state
    if ss["Tahun_Sejak_Naik_Gaji_Jabatan"] > ss["Lama_Bekerja_Tahun"] > 0:
        st.error("Tahun sejak terakhir naik gaji/jabatan tidak boleh lebih dari lama bekerja.")
        st.stop()
    salary = parse_rupiah(ss["salary_text"])
    if not 500_000 <= salary <= 50_000_000:
        st.error("Isi gaji bulanan antara Rp 500.000 dan Rp 50.000.000, misalnya 3.500.000.")
        st.stop()
    entry = {f: ss[f] for f in FEATURES if f in ss}
    entry["Gaji_Bulanan_Rp"] = salary
    row = pd.DataFrame([entry])[FEATURES]
    st.session_state["result"] = {
        "prob": float(pipeline.predict_proba(row)[0, 1]),
        "factors": top_factors(pipeline, row, bundle["stay_profile"]),
    }

# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------
result = st.session_state.get("result")
if result:
    prob, factors = result["prob"], result["factors"]
    level = risk_level(prob)
    info = RISK_LEVELS[level]

    st.divider()
    st.subheader("Hasil prediksi")
    left, right = st.columns([2, 3], gap="large")

    with left:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "valueformat": ".0f"},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": info["color"], "thickness": 0.3},
                "steps": [
                    {"range": [0, RISK_MEDIUM * 100], "color": "rgba(10,172,35,0.12)"},
                    {"range": [RISK_MEDIUM * 100, RISK_HIGH * 100], "color": "rgba(251,179,21,0.15)"},
                    {"range": [RISK_HIGH * 100, 100], "color": "rgba(220,60,61,0.12)"},
                ],
            },
        ))
        gauge.update_layout(height=240, margin=dict(l=40, r=40, t=30, b=10),
                            paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(gauge, width="stretch")
        st.markdown(
            f"<div class='sr-risk' style='border-left-color:{info['color']}'>"
            f"<div class='sr-risk-label'>{info['icon']} Risiko {level}</div>"
            f"<div class='sr-risk-note'>Rendah &lt; {RISK_MEDIUM:.0%} ≤ Sedang &lt; {RISK_HIGH:.0%} ≤ Tinggi"
            "</div></div>",
            unsafe_allow_html=True,
        )

    with right:
        if factors:
            st.markdown("**Faktor yang paling menaikkan risiko**")
            for i, f in enumerate(factors, 1):
                feat = f["feature"]
                st.markdown(
                    f"<div class='sr-factor'>"
                    f"<div class='sr-factor-top'><span>{i}. {label(feat)}</span>"
                    f"<span class='sr-share'>{pct(f['share'], 0)} dari faktor pemicu</span></div>"
                    f"<div class='sr-bar'><div style='width:{f['share'] * 100:.0f}%'></div></div>"
                    f"<div class='sr-value'>Karyawan ini: <b>{show(feat, f['value'])}</b> · "
                    f"umumnya karyawan bertahan: {show(feat, f['typical'])}</div>"
                    f"<div class='sr-tip'>💡 {f['recommendation']}</div></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.success(
                "Tidak ada faktor yang menonjol. Kondisi karyawan ini mirip dengan "
                "karyawan pada umumnya yang bertahan."
            )

    with st.expander("Bagaimana faktor penyebab dihitung?"):
        st.markdown(
            """
Untuk setiap faktor, sistem bertanya **"bagaimana jika faktor ini sama seperti
karyawan pada umumnya yang bertahan?"**, lalu menghitung ulang risikonya.
Semakin besar risiko turun, semakin besar peran faktor itu.

Besarnya penurunan semua faktor pemicu lalu dijumlahkan, dan tiap faktor ditampilkan
sebagai porsinya. Contoh: *Sering lembur 40%* artinya lembur adalah 40% dari seluruh
faktor yang membuat karyawan ini berisiko. Yang ditampilkan hanya 3 faktor terbesar.
"""
        )
    st.caption(
        "⚠️ Hasil ini adalah alat bantu untuk mempertahankan karyawan, "
        "bukan dasar untuk memberhentikan karyawan."
    )
