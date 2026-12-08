"""
Builds an Indonesian-language dataset for the MSME (UMKM) context from the Kaggle dataset.

Run from the project folder:
    python -m src.prepare_data

Source: IBM HR Analytics Employee Attrition & Performance (Kaggle), 1,470 fictional
employees created by IBM. Indonesian employee data is confidential and not publicly
available, so this dataset was translated and adapted:

1. Column names and values are translated into Indonesian
2. Only factors that are also relevant to MSMEs are kept. Corporate factors
   (researcher/director roles, business travel, stock options, hourly rate, etc.)
   and sensitive factors (gender) are dropped
3. IBM job levels 1-5 are condensed into 3 levels common in MSMEs
4. Salary (US dollars) is converted to an MSME-range Rupiah amount, NOT multiplied
   by the exchange rate (that would give Rp 30-300 million/month, unrealistic for
   MSMEs). Method: each employee's salary position relative to peers at the same
   level is kept, then scaled to a reference salary per level (config.BASE_SALARY:
   staff Rp 3M, senior Rp 4M, supervisor Rp 5.5M). Example: an IBM salary 20% below
   the staff-level median -> Rp 2.4M
5. The Sales department (customer-facing) becomes the column
   "Melayani_Pelanggan", the equivalent of cashiers/waiters/sales promoters in MSMEs
6. A Nama_Karyawan column with FICTIONAL Indonesian names is added (randomly
   generated with a fixed seed) to make the data easier to read. The original
   dataset has no names, and this column is NOT used by the model
"""
import numpy as np
import pandas as pd

from src.config import DATA_PATH, BASE_SALARY, RAW_DATA_PATH

YES_NO = {"Yes": "Ya", "No": "Tidak"}

FIRST_NAMES = [
    "Adi", "Agus", "Andi", "Anisa", "Ayu", "Bagus", "Bayu", "Budi", "Citra", "Dani", "Desi", "Dewi",
    "Dimas", "Dina", "Eka", "Eko", "Fajar", "Fitri", "Gilang", "Hana", "Hendra", "Indah", "Intan",
    "Joko", "Kurnia", "Lestari", "Lina", "Made", "Maya", "Nanda", "Nia", "Nur", "Putri", "Putu",
    "Rahmat", "Rani", "Reza", "Rina", "Rizki", "Sari", "Siti", "Sri", "Taufik", "Tika", "Tono",
    "Wahyu", "Wulan", "Yoga", "Yudi", "Yuni",
]
LAST_NAMES = [
    "Pratama", "Saputra", "Wijaya", "Lestari", "Hidayat", "Kurniawan", "Santoso", "Setiawan",
    "Nugroho", "Rahayu", "Wibowo", "Permata", "Purnomo", "Utami", "Siregar", "Nasution", "Hakim",
    "Ramadhan", "Susanto", "Maharani", "Firmansyah", "Anggraini", "Halim", "Sihombing", "Wulandari",
    "Gunawan", "Hartono", "Iskandar", "Kusuma", "Lubis", "Mahendra", "Pangestu", "Putri",
    "Rachman", "Sembiring", "Simanjuntak", "Sudirman", "Syahputra", "Tanjung", "Yulianti",
]


def fictional_names(n: int, seed: int = 42) -> list[str]:
    """Fictional, unique Indonesian names, identical on every run (fixed seed)."""
    rng = np.random.default_rng(seed)
    pairs = [(first, last) for first in FIRST_NAMES for last in LAST_NAMES]
    picks = rng.choice(len(pairs), size=n, replace=False)
    return [f"{pairs[i][0]} {pairs[i][1]}" for i in picks]


MARITAL_STATUS = {"Single": "Lajang", "Married": "Menikah", "Divorced": "Cerai"}


def to_rupiah(ratio: pd.Series, level: pd.Series) -> pd.Series:
    """Salary ratio to the same-level median -> Rupiah, rounded to Rp 50,000."""
    return ((ratio * level.map(BASE_SALARY)) / 50_000).round().astype(int) * 50_000


def convert(raw: pd.DataFrame) -> pd.DataFrame:
    level = raw["JobLevel"].clip(upper=3)
    median_per_level = raw.groupby(level)["MonthlyIncome"].transform("median")
    return pd.DataFrame({
        "ID_Karyawan": raw["EmployeeNumber"],
        "Nama_Karyawan": fictional_names(len(raw)),
        "Umur": raw["Age"],
        "Status_Pernikahan": raw["MaritalStatus"].map(MARITAL_STATUS),
        "Jarak_Rumah_km": raw["DistanceFromHome"],
        "Melayani_Pelanggan": np.where(raw["Department"] == "Sales", "Ya", "Tidak"),
        "Level": level,
        "Gaji_Bulanan_Rp": to_rupiah(raw["MonthlyIncome"] / median_per_level, level),
        "Sering_Lembur": raw["OverTime"].map(YES_NO),
        "Lama_Bekerja_Tahun": raw["YearsAtCompany"],
        "Tahun_Sejak_Naik_Gaji_Jabatan": raw["YearsSinceLastPromotion"],
        "Jumlah_Tempat_Kerja_Sebelumnya": raw["NumCompaniesWorked"],
        "Jumlah_Pelatihan_Tahun_Lalu": raw["TrainingTimesLastYear"],
        "Kepuasan_Kerja": raw["JobSatisfaction"],
        "Kepuasan_Lingkungan_Kerja": raw["EnvironmentSatisfaction"],
        "Keseimbangan_Kerja_Hidup": raw["WorkLifeBalance"],
        "Keterlibatan_Kerja": raw["JobInvolvement"],
        "Resign": raw["Attrition"].map(YES_NO),
    })


def main():
    if not RAW_DATA_PATH.exists():
        raise SystemExit(
            f"Kaggle dataset not found at:\n  {RAW_DATA_PATH}\n"
            "Download it from Kaggle first (see README.md)."
        )
    df = convert(pd.read_csv(RAW_DATA_PATH))
    assert df.notna().all().all(), "Some values failed to translate"
    df.to_csv(DATA_PATH, index=False)
    print(f"Indonesian dataset saved to {DATA_PATH}")
    print(f"{len(df)} employees, {df.shape[1]} columns, {(df['Resign'] == 'Ya').sum()} resigned")


if __name__ == "__main__":
    main()
