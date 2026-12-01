"""Merkezi yapılandırma, dosya yolları ve NASA C-MAPSS sensör fiziksel sözlüğü."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for _dir in (DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Varsayılan veri seti ve temel hiperparametreler
DEFAULT_SUBSET = "FD001"
VALID_SUBSETS = ("FD001", "FD002", "FD003", "FD004")

RANDOM_SEED = 42
RUL_CLIP = 125  # Parçalı doğrusal (piecewise linear) üst sınır — sağlıklı plato
N_SPLITS = 5  # Motor bazlı GroupKFold katman sayısı

# Zaman serisi özellik mühendisliği pencereleri (tümü tamamen nedensel / causal)
ROLLING_WINDOWS: List[int] = [5, 15, 30]
EMA_SPANS: List[int] = [5, 20]
SLOPE_WINDOWS: List[int] = [15, 30]
BASELINE_CYCLES: int = 5  # Motorun sağlıklı başlangıç referansı için ilk N döngü

# Derin öğrenme kayar pencere uzunluğu
SEQ_LEN: int = 30

# Risk alarm eşikleri (döngü cinsinden kalan ömür)
RISK_THRESHOLDS: Dict[str, float] = {
    "critical": 30.0,  # RUL < 30 -> KRİTİK (Acil Bakım)
    "warning": 60.0,   # 30 <= RUL < 60 -> UYARI (Planlı Bakım)
}

# Ham NASA C-MAPSS sütun şeması (26 sütun)
ID_COL = "unit_id"
CYCLE_COL = "cycle"
OP_SETTING_COLS: List[str] = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS: List[str] = [f"s{i}" for i in range(1, 22)]
COLUMN_NAMES: List[str] = [ID_COL, CYCLE_COL] + OP_SETTING_COLS + SENSOR_COLS

# Sabit/düşük varyans eşiği (EDA ve otomatik sensör eleme için)
NEAR_CONSTANT_STD_THRESHOLD: float = 1e-4

# NASA C-MAPSS 21 sensörünün fiziksel havacılık mühendisliği sözlüğü (Saxena et al., 2008)
SENSOR_METADATA: Dict[str, Dict[str, str]] = {
    "s1": {
        "code": "T2",
        "name_en": "Total temperature at fan inlet",
        "name_tr": "Fan Giriş Toplam Sıcaklığı",
        "unit": "°R",
        "component": "Fan",
    },
    "s2": {
        "code": "T24",
        "name_en": "Total temperature at LPC outlet",
        "name_tr": "LPC Çıkış Toplam Sıcaklığı",
        "unit": "°R",
        "component": "Alçak Basınç Kompresörü (LPC)",
    },
    "s3": {
        "code": "T30",
        "name_en": "Total temperature at HPC outlet",
        "name_tr": "HPC Çıkış Toplam Sıcaklığı",
        "unit": "°R",
        "component": "Yüksek Basınç Kompresörü (HPC)",
    },
    "s4": {
        "code": "T50",
        "name_en": "Total temperature at LPT outlet",
        "name_tr": "LPT Çıkış Toplam Sıcaklığı",
        "unit": "°R",
        "component": "Alçak Basınç Türbini (LPT)",
    },
    "s5": {
        "code": "P2",
        "name_en": "Pressure at fan inlet",
        "name_tr": "Fan Giriş Basıncı",
        "unit": "psia",
        "component": "Fan",
    },
    "s6": {
        "code": "P15",
        "name_en": "Total pressure in bypass-duct",
        "name_tr": "Bypass Kanalı Toplam Basıncı",
        "unit": "psia",
        "component": "Bypass Kanalı",
    },
    "s7": {
        "code": "P30",
        "name_en": "Total pressure at HPC outlet",
        "name_tr": "HPC Çıkış Toplam Basıncı",
        "unit": "psia",
        "component": "Yüksek Basınç Kompresörü (HPC)",
    },
    "s8": {
        "code": "Nf",
        "name_en": "Physical fan speed",
        "name_tr": "Fiziksel Fan Devri",
        "unit": "rpm",
        "component": "Fan",
    },
    "s9": {
        "code": "Nc",
        "name_en": "Physical core speed",
        "name_tr": "Fiziksel Çekirdek Devri",
        "unit": "rpm",
        "component": "Motor Çekirdeği",
    },
    "s10": {
        "code": "epr",
        "name_en": "Engine pressure ratio (P50/P2)",
        "name_tr": "Motor Basınç Oranı (EPR)",
        "unit": "oran",
        "component": "Motor Genel",
    },
    "s11": {
        "code": "Ps30",
        "name_en": "Static pressure at HPC outlet",
        "name_tr": "HPC Çıkış Statik Basıncı",
        "unit": "psia",
        "component": "Yüksek Basınç Kompresörü (HPC)",
    },
    "s12": {
        "code": "phi",
        "name_en": "Ratio of fuel flow to Ps30",
        "name_tr": "Yakıt Akışı / Ps30 Oranı",
        "unit": "pps/psi",
        "component": "Yanma Odası / HPC",
    },
    "s13": {
        "code": "NRf",
        "name_en": "Corrected fan speed",
        "name_tr": "Düzeltilmiş Fan Devri",
        "unit": "rpm",
        "component": "Fan",
    },
    "s14": {
        "code": "NRc",
        "name_en": "Corrected core speed",
        "name_tr": "Düzeltilmiş Çekirdek Devri",
        "unit": "rpm",
        "component": "Motor Çekirdeği",
    },
    "s15": {
        "code": "BPR",
        "name_en": "Bypass Ratio",
        "name_tr": "Bypass Oranı",
        "unit": "oran",
        "component": "Bypass Kanalı",
    },
    "s16": {
        "code": "farB",
        "name_en": "Burner fuel-air ratio",
        "name_tr": "Yanma Odası Yakıt-Hava Oranı",
        "unit": "oran",
        "component": "Yanma Odası",
    },
    "s17": {
        "code": "htBleed",
        "name_en": "Bleed Enthalpy",
        "name_tr": "Hava Tahliye Entalpisi",
        "unit": "btu/lbm",
        "component": "Kompresör Tahliye",
    },
    "s18": {
        "code": "Nf_dmd",
        "name_en": "Demanded fan speed",
        "name_tr": "Talep Edilen Fan Devri",
        "unit": "rpm",
        "component": "Kontrol Sistemi",
    },
    "s19": {
        "code": "PCNfR_dmd",
        "name_en": "Demanded corrected fan speed",
        "name_tr": "Talep Edilen Düzeltilmiş Fan Devri",
        "unit": "%",
        "component": "Kontrol Sistemi",
    },
    "s20": {
        "code": "W31",
        "name_en": "HPT coolant bleed",
        "name_tr": "HPT Soğutma Havası Akışı",
        "unit": "lbm/s",
        "component": "Yüksek Basınç Türbini (HPT)",
    },
    "s21": {
        "code": "W32",
        "name_en": "LPT coolant bleed",
        "name_tr": "LPT Soğutma Havası Akışı",
        "unit": "lbm/s",
        "component": "Alçak Basınç Türbini (LPT)",
    },
}

OP_SETTING_METADATA: Dict[str, str] = {
    "op_setting_1": "Uçuş İrtifası (Operasyonel Ayar 1)",
    "op_setting_2": "Mach Sayısı (Operasyonel Ayar 2)",
    "op_setting_3": "Gaz Kolu Açısı — TRA (Operasyonel Ayar 3)",
}


def format_sensor_label(sensor_col: str) -> str:
    """Sensör kodu için okunabilir Türkçe mühendislik etiketi döndürür."""
    meta = SENSOR_METADATA.get(sensor_col)
    if not meta:
        return OP_SETTING_METADATA.get(sensor_col, sensor_col)
    return f"{sensor_col.upper()} ({meta['code']} — {meta['name_tr']})"
