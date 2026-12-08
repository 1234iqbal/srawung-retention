"""
Explains prediction results: risk level, contributing factors, and recommended actions.
"""
import numpy as np
import pandas as pd

from src.config import FEATURES, RISK_HIGH, RISK_MEDIUM

RECOMMENDATIONS = {
    "Sering_Lembur": "Evaluasi beban kerja dan pembagian shift. Batasi lembur rutin atau beri uang lembur yang sepadan.",
    "Gaji_Bulanan_Rp": "Gajinya lebih rendah dari karyawan yang bertahan. Pertimbangkan penyesuaian gaji, bonus kinerja, atau tunjangan.",
    "Level": "Karyawan di level awal perlu melihat jenjang karier yang jelas, misalnya jalur ke kepala shift.",
    "Melayani_Pelanggan": "Melayani pelanggan langsung itu melelahkan. Beri rotasi tugas, waktu istirahat cukup, dan apresiasi.",
    "Kepuasan_Kerja": "Adakan obrolan empat mata untuk memahami apa yang membuat pekerjaannya kurang memuaskan.",
    "Kepuasan_Lingkungan_Kerja": "Perbaiki suasana kerja: fasilitas, kebersihan, dan hubungan antar rekan di outlet.",
    "Keseimbangan_Kerja_Hidup": "Atur jadwal shift yang lebih manusiawi dan pastikan hari libur cukup.",
    "Keterlibatan_Kerja": "Libatkan dalam keputusan kecil di outlet atau beri tanggung jawab yang lebih bermakna.",
    "Tahun_Sejak_Naik_Gaji_Jabatan": "Sudah lama tidak naik gaji/jabatan. Diskusikan rencana kenaikan atau target yang jelas.",
    "Lama_Bekerja_Tahun": "Karyawan baru paling rawan keluar. Perkuat onboarding dan beri rekan senior sebagai pendamping.",
    "Jarak_Rumah_km": "Rumahnya jauh. Pertimbangkan uang transport, penempatan di outlet terdekat, atau shift yang menyesuaikan.",
    "Umur": "Karyawan muda cenderung mencari pengalaman baru. Tawarkan pelatihan dan kesempatan berkembang.",
    "Status_Pernikahan": "Karyawan lajang lebih mudah berpindah kerja. Bangun keterikatan lewat kebersamaan tim dan peluang berkembang.",
    "Jumlah_Tempat_Kerja_Sebelumnya": "Riwayat sering pindah kerja. Bangun keterikatan sejak awal lewat onboarding dan target yang jelas.",
    "Jumlah_Pelatihan_Tahun_Lalu": "Jarang mendapat pelatihan. Beri pelatihan rutin supaya karyawan merasa berkembang.",
}


def risk_level(prob: float) -> str:
    if prob >= RISK_HIGH:
        return "Tinggi"
    if prob >= RISK_MEDIUM:
        return "Sedang"
    return "Rendah"


def top_factors(pipeline, row: pd.DataFrame, stay_profile: dict,
                features=FEATURES, k: int = 3) -> list[dict]:
    """
    Find the factors that raise an employee's risk the most.

    The approach is a simple "what if": for each factor, its value is replaced
    with the typical value of employees who STAYED, and the risk is recomputed.
    The more the risk drops, the bigger that factor's role.

    The drop is measured on the log-odds scale (not percent), so it stays
    meaningful even when the risk is already very high (e.g. 99%). The result is
    shown as a share: what percentage of all risk drivers this factor contributes.
    """
    base = _log_odds(pipeline, row)
    factors = []
    for feat in features:
        if row[feat].iloc[0] == stay_profile[feat]:
            continue
        changed = row.copy()
        changed[feat] = stay_profile[feat]
        drop = base - _log_odds(pipeline, changed)
        if drop > 0.05:
            factors.append({
                "feature": feat,
                "impact": drop,
                "value": row[feat].iloc[0],
                "typical": stay_profile[feat],
                "recommendation": RECOMMENDATIONS.get(feat, ""),
            })
    total = sum(f["impact"] for f in factors)
    for f in factors:
        f["share"] = f["impact"] / total
    return sorted(factors, key=lambda f: f["impact"], reverse=True)[:k]


def _log_odds(pipeline, row: pd.DataFrame) -> float:
    p = float(np.clip(pipeline.predict_proba(row)[0, 1], 1e-6, 1 - 1e-6))
    return float(np.log(p / (1 - p)))
