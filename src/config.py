"""
Shared configuration: file paths, column lists, display labels, and colors.

Every other file reads its settings from here, so anything that needs changing
(e.g. the dataset file name) only has to be changed in one place.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
# Original Kaggle dataset (English, employees of a large corporation)
RAW_DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
# Indonesian-language dataset adapted for MSMEs (UMKM), created by src/prepare_data.py
DATA_PATH = ROOT / "data" / "dataset_karyawan_umkm.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

KAGGLE_URL = "https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset"

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Dataset columns (Indonesian, MSME context)
# ---------------------------------------------------------------------------
ID_COL = "ID_Karyawan"
NAME_COL = "Nama_Karyawan"  # fictional name, display only (not used by the model)
TARGET = "Resign"  # value to predict: "Ya" = resigned, "Tidak" = stayed

# Numeric columns -> scaled with StandardScaler
NUMERIC = [
    "Umur",
    "Jarak_Rumah_km",
    "Level",                           # 1 = staff, 2 = senior/shift lead, 3 = supervisor/manager
    "Gaji_Bulanan_Rp",                 # monthly salary in Rupiah
    "Lama_Bekerja_Tahun",
    "Tahun_Sejak_Naik_Gaji_Jabatan",
    "Jumlah_Tempat_Kerja_Sebelumnya",
    "Jumlah_Pelatihan_Tahun_Lalu",
    "Kepuasan_Kerja",                  # 1-4
    "Kepuasan_Lingkungan_Kerja",       # 1-4
    "Keseimbangan_Kerja_Hidup",        # 1-4
    "Keterlibatan_Kerja",              # 1-4
]

# Categorical columns -> converted to numbers with One-Hot Encoding
CATEGORICAL = [
    "Status_Pernikahan",               # Single / Married / Divorced
    "Sering_Lembur",                   # Yes / No
    "Melayani_Pelanggan",              # Yes / No
]

FEATURES = NUMERIC + CATEGORICAL

# Salary column in Rupiah (used in the form & CSV upload, then converted to a ratio)
SALARY_COL = "Gaji_Bulanan_Rp"

# Median salary per level in the dataset, used to convert IBM salaries to Rupiah.
# Assumes the typical salary range of retail & F&B MSMEs in Indonesia.
BASE_SALARY = {1: 3_000_000, 2: 4_000_000, 3: 5_500_000}

# ---------------------------------------------------------------------------
# Display labels
# ---------------------------------------------------------------------------
FEATURE_LABELS = {
    "Umur": "Umur",
    "Jarak_Rumah_km": "Jarak rumah ke tempat kerja (km)",
    "Level": "Level jabatan",
    "Gaji_Bulanan_Rp": "Gaji bulanan",
    "Lama_Bekerja_Tahun": "Lama bekerja di usaha ini (tahun)",
    "Tahun_Sejak_Naik_Gaji_Jabatan": "Tahun sejak terakhir naik gaji/jabatan",
    "Jumlah_Tempat_Kerja_Sebelumnya": "Jumlah tempat kerja sebelumnya",
    "Jumlah_Pelatihan_Tahun_Lalu": "Jumlah pelatihan tahun lalu",
    "Kepuasan_Kerja": "Kepuasan kerja",
    "Kepuasan_Lingkungan_Kerja": "Kepuasan lingkungan kerja",
    "Keseimbangan_Kerja_Hidup": "Keseimbangan kerja-hidup",
    "Keterlibatan_Kerja": "Keterlibatan kerja",
    "Status_Pernikahan": "Status pernikahan",
    "Sering_Lembur": "Sering lembur",
    "Melayani_Pelanggan": "Melayani pelanggan langsung",
}

# 1-4 scale for survey columns
SCALE_4 = {1: "1 - Rendah", 2: "2 - Sedang", 3: "3 - Tinggi", 4: "4 - Sangat tinggi"}
WLB_SCALE = {1: "1 - Buruk", 2: "2 - Cukup", 3: "3 - Baik", 4: "4 - Sangat baik"}
LEVEL_SCALE = {
    1: "Staf (kasir, pelayan, barista, kurir, dll.)",
    2: "Senior / kepala shift",
    3: "Supervisor / manajer outlet",
}
SCALES = {
    "Kepuasan_Kerja": SCALE_4,
    "Kepuasan_Lingkungan_Kerja": SCALE_4,
    "Keterlibatan_Kerja": SCALE_4,
    "Keseimbangan_Kerja_Hidup": WLB_SCALE,
    "Level": LEVEL_SCALE,
}


def label(feature: str) -> str:
    """Human-readable factor name."""
    return FEATURE_LABELS.get(feature, feature.replace("_", " "))


def show(feature: str, value) -> str:
    """Human-readable value, e.g. 1 -> '1 - Rendah', 2500000 -> 'Rp 2.500.000'."""
    if feature == SALARY_COL:
        return "Rp " + f"{float(value):,.0f}".replace(",", ".")
    if feature in SCALES:
        short = {1: "Staf", 2: "Senior / kepala shift", 3: "Supervisor / manajer"}
        scale = short if feature == "Level" else SCALES[feature]
        return scale.get(int(round(float(value))), str(value))
    if isinstance(value, (int, float)):
        return f"{value:,.0f}".replace(",", ".")
    return str(value)


# ---------------------------------------------------------------------------
# Chart colors (palette validated as colorblind-safe)
# ---------------------------------------------------------------------------
COLOR_STAY = "#257de0"    # blue   -> employee stayed
COLOR_LEAVE = "#f47230"   # orange -> employee resigned
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed order per model

# Risk status colors, always shown together with an icon + text
RISK_LEVELS = {
    "Rendah": {"color": "#0aac23", "icon": "🟢"},
    "Sedang": {"color": "#fbb315", "icon": "🟡"},
    "Tinggi": {"color": "#dc3c3d", "icon": "🔴"},
}
# Risk score thresholds
RISK_MEDIUM = 0.30
RISK_HIGH = 0.60
