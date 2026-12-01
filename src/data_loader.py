"""NASA C-MAPSS veri seti indirme, yükleme, RUL hesaplama ve kullanıcı dosyası ayrıştırma."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path
from typing import BinaryIO, Tuple, Union

import numpy as np
import pandas as pd

from src.config import (
    COLUMN_NAMES,
    CYCLE_COL,
    DATA_RAW_DIR,
    DEFAULT_SUBSET,
    ID_COL,
    RUL_CLIP,
    VALID_SUBSETS,
)

# Güvenilir indirme kaynakları (birincil ve yedek)
GITHUB_RAW_MIRRORS = [
    "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master",
    "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData",
]
NASA_ZIP_URLS = [
    "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
    "https://ti.arc.nasa.gov/c/6/",
]


def _download_url(url: str, dest: Path, timeout: int = 30) -> bool:
    """Tek bir URL'den dosya indirmeyi dener."""
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (predictive-maintenance-rul)"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = resp.read()
            if len(data) < 100:
                return False
            dest.write_bytes(data)
            return True
    except Exception:
        return False


def download_cmapss(subset: str = DEFAULT_SUBSET, force: bool = False) -> Tuple[Path, Path, Path]:
    """NASA C-MAPSS ham dosyalarını indirir ve yerel yollarını döndürür."""
    if subset not in VALID_SUBSETS:
        raise ValueError(f"Geçersiz alt küme '{subset}'. Geçerliler: {VALID_SUBSETS}")

    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    filenames = (f"train_{subset}.txt", f"test_{subset}.txt", f"RUL_{subset}.txt")
    paths = tuple(DATA_RAW_DIR / name for name in filenames)

    if not force and all(p.exists() and p.stat().st_size > 100 for p in paths):
        return paths  # type: ignore[return-value]

    # 1) Hızlı yol: doğrudan raw metin dosyalarını indir
    for base_url in GITHUB_RAW_MIRRORS:
        ok = True
        for name, dest in zip(filenames, paths):
            if not _download_url(f"{base_url}/{name}", dest):
                ok = False
                break
        if ok and all(p.exists() and p.stat().st_size > 100 for p in paths):
            print(f"[INFO] NASA C-MAPSS {subset} dosyaları indirildi ({base_url}).")
            return paths  # type: ignore[return-value]

    # 2) Yedek yol: NASA resmi CMAPSSData.zip arşivi
    zip_path = DATA_RAW_DIR / "CMAPSSData.zip"
    for url in NASA_ZIP_URLS:
        if _download_url(url, zip_path, timeout=60):
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    for member in zf.namelist():
                        base_name = Path(member).name
                        if base_name in filenames:
                            (DATA_RAW_DIR / base_name).write_bytes(zf.read(member))
                if all(p.exists() and p.stat().st_size > 100 for p in paths):
                    print(f"[INFO] NASA C-MAPSS {subset} dosyaları arşivden çıkarıldı ({url}).")
                    return paths  # type: ignore[return-value]
            except zipfile.BadZipFile:
                zip_path.unlink(missing_ok=True)

    raise RuntimeError(
        f"NASA C-MAPSS {subset} indirilemedi. Lütfen internet bağlantısını kontrol edin "
        f"veya dosyaları manuel olarak {DATA_RAW_DIR} dizinine yerleştirin."
    )


def _read_raw_txt(path: Path) -> pd.DataFrame:
    """Boşlukla ayrılmış ham NASA C-MAPSS dosyasını okur ve tiplerini düzenler."""
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="c")
    df = df.iloc[:, : len(COLUMN_NAMES)].copy()
    df.columns = COLUMN_NAMES
    df[ID_COL] = df[ID_COL].astype(int)
    df[CYCLE_COL] = df[CYCLE_COL].astype(int)
    return df.sort_values([ID_COL, CYCLE_COL]).reset_index(drop=True)


def add_train_rul(train_df: pd.DataFrame, rul_clip: int | None = RUL_CLIP) -> pd.DataFrame:
    """Eğitim verisine gerçek (rul_raw) ve parçalı doğrusal kırpılmış (rul) hedef ekler."""
    df = train_df.copy()
    max_cycles = df.groupby(ID_COL)[CYCLE_COL].transform("max")
    df["rul_raw"] = (max_cycles - df[CYCLE_COL]).astype(np.float32)
    if rul_clip is not None:
        df["rul"] = np.minimum(df["rul_raw"], float(rul_clip)).astype(np.float32)
    else:
        df["rul"] = df["rul_raw"].astype(np.float32)
    return df


def load_cmapss(
    subset: str = DEFAULT_SUBSET,
    rul_clip: int | None = RUL_CLIP,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Eğitim, test ve test son-döngü gerçek RUL DataFrame'lerini yükler.

    Not: Test seti gerçek RUL değerleri resmi NASA benchmark protokolüne uygun olarak
    kırpılmadan (unclipped) değerlendirilir; yalnızca eğitim hedefi `rul_clip` ile sınırlandırılır.
    """
    train_path, test_path, rul_path = download_cmapss(subset=subset)

    train_df = add_train_rul(_read_raw_txt(train_path), rul_clip=rul_clip)
    test_df = _read_raw_txt(test_path)

    rul_values = pd.read_csv(rul_path, sep=r"\s+", header=None).iloc[:, 0].to_numpy(dtype=np.float32)
    test_units = test_df.groupby(ID_COL)[CYCLE_COL].max().reset_index()
    test_units.columns = [ID_COL, "max_cycle"]
    if len(test_units) != len(rul_values):
        raise ValueError(
            f"Test motor sayısı ({len(test_units)}) ile RUL satır sayısı ({len(rul_values)}) uyuşmuyor!"
        )
    test_units["rul_true"] = rul_values

    # Test verisine tüm geçmiş döngülerin gerçek RUL bilgisini de (yalnızca değerlendirme/grafik için) ekle
    test_df = test_df.merge(test_units[[ID_COL, "max_cycle", "rul_true"]], on=ID_COL, how="left")
    test_df["rul_true_cycle"] = (test_df["rul_true"] + (test_df["max_cycle"] - test_df[CYCLE_COL])).astype(
        np.float32
    )
    test_df = test_df.drop(columns=["max_cycle", "rul_true"])

    return train_df, test_df, test_units


def parse_uploaded_sensor_file(source: Union[Path, str, bytes, BinaryIO]) -> pd.DataFrame:
    """Kullanıcının yüklediği CSV veya ham NASA TXT sensör dosyasını standart şemaya dönüştürür."""
    if isinstance(source, (str, Path)):
        raw_bytes = Path(source).read_bytes()
    elif isinstance(source, bytes):
        raw_bytes = source
    else:
        raw_bytes = source.read()

    text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    if not text:
        raise ValueError("Yüklenen dosya boş.")

    first_line = text.splitlines()[0].strip()
    has_comma = "," in first_line
    has_header = any(tok in first_line.lower() for tok in ("unit_id", "cycle", "s2", "s11", "op_setting"))

    if has_comma:
        df = pd.read_csv(io.StringIO(text), header=0 if has_header else None)
    else:
        df = pd.read_csv(io.StringIO(text), sep=r"\s+", header=0 if has_header else None)

    if not has_header:
        if df.shape[1] < len(COLUMN_NAMES):
            raise ValueError(
                f"Başlıksız dosya en az {len(COLUMN_NAMES)} sütun içermelidir; "
                f"bulunan sütun sayısı: {df.shape[1]}"
            )
        df = df.iloc[:, : len(COLUMN_NAMES)].copy()
        df.columns = COLUMN_NAMES
    else:
        # Eksik unit_id varsa tek motor varsay
        if ID_COL not in df.columns:
            df[ID_COL] = 1
        if CYCLE_COL not in df.columns:
            df[CYCLE_COL] = df.groupby(ID_COL).cumcount() + 1
        missing = [c for c in COLUMN_NAMES if c not in df.columns]
        if missing:
            raise ValueError(f"CSV dosyasında eksik sütunlar var: {missing}")
        df = df[COLUMN_NAMES].copy()

    df[ID_COL] = pd.to_numeric(df[ID_COL], errors="raise").astype(int)
    df[CYCLE_COL] = pd.to_numeric(df[CYCLE_COL], errors="raise").astype(int)
    for col in COLUMN_NAMES[2:]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(np.float64)

    return df.sort_values([ID_COL, CYCLE_COL]).reset_index(drop=True)


if __name__ == "__main__":
    tr, te, y_te = load_cmapss(DEFAULT_SUBSET)
    print(f"Eğitim seti: {tr.shape} | Motor sayısı: {tr[ID_COL].nunique()}")
    print(f"Test seti  : {te.shape} | Motor sayısı: {te[ID_COL].nunique()}")
    print(
        f"Test gerçek RUL özeti -> min: {y_te['rul_true'].min():.0f}, "
        f"medyan: {y_te['rul_true'].median():.1f}, max: {y_te['rul_true'].max():.0f}"
    )
