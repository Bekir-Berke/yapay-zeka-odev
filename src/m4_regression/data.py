"""Modül 4 – Tablo regresyon: Ames Housing (OpenML id=42165).

Iowa, Ames'te 2006–2010 arasında satılan 1.460 konut, 79 öznitelik;
hedef `SalePrice` (sağa çarpık dağılım → log dönüşümü gerekir).
Kaynak: https://www.openml.org/d/42165  (De Cock, J. Statistics Education, 2011)
"""
import pandas as pd

from src.common.config import raw_dir

OPENML_ID = 42165
DATA_DIR = raw_dir("m4_regression")
FILE = DATA_DIR / "ames_housing.csv"
TARGET = "SalePrice"


def download() -> None:
    """Ames Housing verisini OpenML'den indirip CSV olarak kaydeder (varsa atlar)."""
    if FILE.exists():
        print(f"[m4] Ames Housing zaten mevcut: {FILE}")
        return
    from sklearn.datasets import fetch_openml

    print("[m4] Ames Housing OpenML'den indiriliyor")
    bunch = fetch_openml(data_id=OPENML_ID, as_frame=True,
                         data_home=str(DATA_DIR / "openml_cache"))
    bunch.frame.to_csv(FILE, index=False)


def load() -> pd.DataFrame:
    """Ham Ames Housing CSV'sini okur."""
    return pd.read_csv(FILE)
