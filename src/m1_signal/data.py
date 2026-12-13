"""Modül 1 – Sinyal: MIT-BIH Aritmi Veritabanı (PhysioNet).

48 adet, ~30 dakikalık, 360 Hz örneklenmiş, 2 kanallı EKG kaydı ve
kardiyologlarca işaretlenmiş atım etiketleri (annotation).
Kaynak: https://physionet.org/content/mitdb/1.0.0/
"""
import wfdb

from src.common.config import raw_dir

DB_NAME = "mitdb"
# Veritabanındaki 48 kaydın numaraları (PhysioNet RECORDS dosyasıyla aynı).
RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
]
DATA_DIR = raw_dir("m1_signal") / DB_NAME


def download() -> None:
    """Eksik kayıtları PhysioNet'ten indirir (.dat sinyal, .hea başlık, .atr etiket)."""
    missing = [r for r in RECORDS if not (DATA_DIR / f"{r}.atr").exists()]
    if not missing:
        print(f"[m1] MIT-BIH zaten mevcut: {DATA_DIR}")
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[m1] {len(missing)} kayıt indiriliyor -> {DATA_DIR}")
    wfdb.dl_database(DB_NAME, dl_dir=str(DATA_DIR), records=missing,
                     annotators=["atr"])


def load_record(record: str):
    """Bir kaydın sinyalini ve atım etiketlerini döndürür."""
    signal = wfdb.rdrecord(str(DATA_DIR / record))
    annotation = wfdb.rdann(str(DATA_DIR / record), "atr")
    return signal, annotation
