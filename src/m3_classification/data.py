"""Modül 3 – Tablo sınıflandırma: UCI Bank Marketing (id=222).

Portekizli bir bankanın telefonla pazarlama kampanyası: 45.211 görüşme,
16 öznitelik; hedef `y` = müşteri vadeli mevduat açtı mı (yes/no).
Kaynak: https://archive.ics.uci.edu/dataset/222/bank+marketing
(Moro, Cortez & Rita, Decision Support Systems, 2014)

Not: `duration` (görüşme süresi) görüşme bitmeden bilinemez; tahmin anında
mevcut olmadığı için modellemede çıkarılmalıdır (veri sızıntısı).
"""
import pandas as pd

from src.common.config import raw_dir

UCI_ID = 222
DATA_DIR = raw_dir("m3_classification")
FILE = DATA_DIR / "bank_marketing.csv"
TARGET = "y"


def download() -> None:
    """UCI Bank Marketing verisini indirip CSV olarak kaydeder (varsa atlar)."""
    if FILE.exists():
        print(f"[m3] Bank Marketing zaten mevcut: {FILE}")
        return
    from ucimlrepo import fetch_ucirepo

    print("[m3] UCI Bank Marketing indiriliyor")
    repo = fetch_ucirepo(id=UCI_ID)
    df = pd.concat([repo.data.features, repo.data.targets], axis=1)
    df.to_csv(FILE, index=False)


def load() -> pd.DataFrame:
    """Ham Bank Marketing CSV'sini okur."""
    return pd.read_csv(FILE)
