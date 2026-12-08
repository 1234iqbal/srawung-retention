import streamlit as st

from src.config import KAGGLE_URL
from src.ui import cards, page_header, section, steps

page_header(
    "Tentang Srawung Retention",
    "Sistem cerdas untuk memprediksi risiko resign karyawan UMKM, modul retensi dari Srawung.AI.",
    crumb="TENTANG",
)

# ---------------------------------------------------------------------------
# Method
# ---------------------------------------------------------------------------
section("METODE", "Learning: sistem belajar dari contoh",
        "Pola resign tidak ditulis manual sebagai aturan, tetapi ditemukan sendiri oleh model "
        "dari data karyawan yang pernah resign dan yang bertahan.")

STEPS = [
    ("Data", "1.470 karyawan dari Kaggle, disesuaikan dengan kondisi UMKM Indonesia."),
    ("Rapikan data", "Jawaban seperti Ya/Tidak diubah jadi angka, dan semua angka disetarakan skalanya supaya adil. (Preprocessing)"),
    ("Bagi data", "80% data untuk belajar, 20% disimpan sebagai soal ujian yang tidak pernah dilihat sistem. (Train-test split)"),
    ("Seimbangkan", "Contoh karyawan resign cuma 16%, jadi diperbanyak supaya sistem tidak hanya hafal yang bertahan. (Oversampling)"),
    ("Latih & pilih", "4 model diuji 5 kali dengan soal berbeda, yang nilainya paling tinggi dipakai. (Cross-validation, F1)"),
]
steps(STEPS, 5)

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
section("MODEL", "Empat model yang dibandingkan")
cards(
    [
        ("📈", "Logistic Regression", "Menghitung peluang resign dari bobot tiap faktor. Sederhana dan mudah dijelaskan."),
        ("🌳", "Decision Tree", "Membuat pohon pertanyaan, misalnya: lembur? → gaji di bawah rekan? → resign."),
        ("🌲", "Random Forest", "Gabungan ratusan decision tree yang melakukan voting untuk satu keputusan."),
        ("🧠", "MLP (Neural Network)",
         "Jaringan saraf <i>feed forward</i> 2 lapisan tersembunyi (32 dan 16 neuron). Di Neural "
         "Network Zoo termasuk keluarga <b>Feed Forward / Deep Feed Forward</b>."),
    ],
    4,
)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
section("DATASET", "Dari data IBM ke konteks UMKM Indonesia",
        "Data karyawan Indonesia bersifat rahasia dan tidak tersedia publik. Karena itu dataset "
        "IBM HR Analytics dari Kaggle diterjemahkan dan disesuaikan.")
left, right = st.columns([3, 2], gap="large")
with left:
    with st.container(border=True):
        st.markdown(
            """
| Penyesuaian | Alasan |
|---|---|
| Nama kolom & isi diterjemahkan | Mudah dipahami pengguna Indonesia |
| Faktor korporat dibuang (jabatan peneliti/direktur, dinas luar kota, opsi saham) | Tidak ada di UMKM |
| Jenis kelamin tidak dipakai | Mencegah diskriminasi |
| Level 1–5 → 3 level (staf, senior, supervisor) | Struktur UMKM lebih sederhana |
| Gaji dolar → **Rupiah kisaran UMKM** (staf ± Rp 3 jt, senior ± Rp 4 jt, supervisor ± Rp 5,5 jt) | Dikali kurs hasilnya Rp 30–300 jt/bulan, tidak masuk akal untuk UMKM |
| Bagian Sales → **Melayani pelanggan langsung** | Padanan kasir, pelayan, SPG |
| Ditambah **nama fiktif** | Supaya data mudah dibaca. Tidak dipakai model |
"""
        )
with right:
    with st.container(border=True):
        st.markdown("**Sumber data**")
        st.markdown(f"[IBM HR Analytics Employee Attrition & Performance]({KAGGLE_URL}) di Kaggle. "
                    "1.470 karyawan fiktif buatan IBM untuk keperluan belajar.")
        st.markdown("**File di project**")
        st.markdown("- `data/WA_Fn-UseC_-HR-Employee-Attrition.csv`: asli dari Kaggle\n"
                    "- `data/dataset_karyawan_umkm.csv`: versi Bahasa Indonesia\n"
                    "- `src/prepare_data.py`: script penyesuaiannya")

# ---------------------------------------------------------------------------
# References & ethics
# ---------------------------------------------------------------------------
section("REFERENSI", "Sumber yang dipakai")
cards(
    [
        ("📊", "Kaggle", f"<a href='{KAGGLE_URL}' target='_blank'>IBM HR Analytics Employee Attrition</a>: dataset."),
        ("🧪", "scikit-learn", "<a href='https://scikit-learn.org/stable/' target='_blank'>scikit-learn.org</a>: preprocessing, model, evaluasi."),
        ("🧠", "Neural Network Zoo", "<a href='https://www.asimovinstitute.org/neural-network-zoo' target='_blank'>Asimov Institute</a>: arsitektur MLP."),
        ("📝", "Medium", "Artikel tutorial prediksi attrition dan penanganan data tidak seimbang."),
        ("🖥️", "Streamlit", "<a href='https://streamlit.io/' target='_blank'>streamlit.io</a>: pembuatan website."),
    ],
    5,
)

section("BATASAN & ETIKA", "Dipakai dengan bijak")
cards(
    [
        ("⚠️", "Data fiktif", "Model dilatih dari data fiktif IBM. Untuk dipakai nyata, perlu dilatih ulang dengan data karyawan asli pengguna Srawung."),
        ("🤝", "Untuk mempertahankan", "Hasil prediksi adalah alat bantu untuk mempertahankan karyawan, bukan dasar untuk memberhentikan."),
        ("🔒", "Privasi", "Data yang di-upload hanya diproses sementara dan tidak disimpan."),
    ],
    3,
)
