# 🤝 Srawung Retention

**Sistem Prediksi Risiko Resign Karyawan Menggunakan Metode Learning**

Tugas Akhir Mata Kuliah Sistem Cerdas. Modul retensi dari Srawung.AI.

Website ini memprediksi seberapa besar risiko seorang karyawan akan resign, menjelaskan
faktor penyebabnya, dan memberi saran tindakan supaya karyawan tetap bertahan.

---

## Cara menjalankan

### 1. Download dataset
1. Buka https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
2. Klik **Download**, lalu ekstrak file zip-nya
3. Simpan file `WA_Fn-UseC_-HR-Employee-Attrition.csv` ke folder `data/`

### 2. Siapkan Python
Jalankan dari folder project ini:
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Buat dataset Indonesia & latih model
```bash
python -m src.prepare_data   # membuat data/dataset_karyawan_umkm.csv
python -m src.train          # melatih 4 model, menyimpan yang terbaik ke models/
```
`run.sh` otomatis menjalankan langkah ini kalau model belum ada.

### 4. Jalankan website
```bash
./run.sh
```
Script ini selalu memakai Python milik project (`.venv`). Jangan menjalankan
`streamlit run app.py` langsung kalau komputermu punya Python lain (misalnya
Miniconda), karena bisa muncul error `No module named 'joblib'`.
Website terbuka otomatis di browser (biasanya http://localhost:8501).

---

## Halaman website

| Halaman | Isi |
|---|---|
| 🏠 Beranda | Masalah, solusi, dan ringkasan angka |
| 📊 Eksplorasi Data | Grafik pola resign: lembur, status pernikahan, level, gaji, dll. + tabel data dengan pencarian nama |
| 🔮 Prediksi Individu | Form satu karyawan (gaji dalam Rupiah) → skor risiko, 3 faktor penyebab, saran tindakan |
| 📁 Prediksi Massal | Upload CSV (kolom `Nama_Karyawan`, `Gaji_Bulanan_Rp`, dll.) → daftar diurutkan dari risiko tertinggi |
| 🧪 Evaluasi Model | Perbandingan 4 model, confusion matrix, kurva ROC, faktor terpenting |
| ℹ️ Tentang | Metode, referensi, batasan & etika |

## Struktur folder

```
srawung Retention/
├── app.py                  # pintu masuk website + menu navigasi
├── views/                  # 6 halaman website
├── src/
│   ├── prepare_data.py     # data IBM → versi Bahasa Indonesia / UMKM + nama fiktif
│   ├── config.py           # pengaturan: lokasi file, kolom, label Indonesia, warna
│   ├── data.py             # membaca & melengkapi data karyawan
│   ├── train.py            # melatih & membandingkan 4 model
│   ├── explain.py          # tingkat risiko, faktor penyebab, saran tindakan
│   └── ui.py               # fungsi bantu tampilan
├── data/                   # dataset Kaggle asli + dataset_karyawan_umkm.csv
├── static/                 # logo & ikon
├── models/                 # model hasil training (dibuat oleh src/train.py)
└── requirements.txt
```

## Metode singkat

1. **Data**: 1.470 karyawan (IBM HR Analytics, Kaggle), ±16% resign, diterjemahkan dan disesuaikan ke konteks UMKM:
   faktor korporat & jenis kelamin dibuang, level 1–5 → 3 level, gaji dolar → Rupiah kisaran UMKM
   (bukan dikali kurs), bagian Sales → "melayani pelanggan langsung", ditambah nama fiktif
   (tidak dipakai model). Lihat `src/prepare_data.py`.
2. **Preprocessing**: One-Hot Encoding untuk kategori, StandardScaler untuk angka
3. **Split**: 80% belajar, 20% ujian (stratified)
4. **Penyeimbangan**: random oversampling data resign, hanya pada data belajar
5. **Model**: Logistic Regression, Decision Tree, Random Forest, MLP (Neural Network)
6. **Pemilihan**: F1-score tertinggi dari 5-fold cross-validation; jika hampir seri (selisih < 0,01), pilih model paling sederhana
7. **Penjelasan**: permutation importance (global) dan analisis "bagaimana jika" per karyawan

## Hasil

| Model | F1 (CV) | Akurasi | Recall | Presisi | F1 | AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0,479 | 77,6% | 76,6% | 39,6% | 0,522 | 0,824 |
| Decision Tree | 0,449 | 74,5% | 51,1% | 31,6% | 0,390 | 0,698 |
| **Random Forest** (terpilih) | **0,514** | 84,7% | 46,8% | 52,4% | 0,494 | 0,781 |
| MLP (Neural Network) | 0,443 | 82,0% | 55,3% | 44,8% | 0,495 | 0,740 |

Angka uji dari 20% data ujian (294 karyawan).

## Deploy online (gratis)

1. Upload folder ini ke GitHub, **termasuk** `data/` dan `models/`
2. Buka https://share.streamlit.io, login dengan GitHub
3. Pilih repository, isi *Main file path* dengan `app.py`, klik **Deploy**

## Referensi

- Kaggle: IBM HR Analytics Employee Attrition & Performance
- scikit-learn: https://scikit-learn.org/stable/
- Neural Network Zoo: https://www.asimovinstitute.org/neural-network-zoo
- Streamlit: https://streamlit.io/
- Medium: artikel tutorial prediksi attrition & imbalanced data
