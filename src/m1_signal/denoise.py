"""Filtre değerlendirmesi: bilinen gürültü eklenmiş EKG üzerinde SNR, spektral
yakınsama ve DTW.

Gerçek kayıtlarda "temiz" sinyal bilinmediği için kontrollü deney yapılır:
1. Temiz referans: görece temiz kayıtların MLII sinyali; taban çizgisi iki
   aşamalı medyan filtreyle (200 ms + 600 ms) çıkarılır (de Chazal vd., 2004).
   Yüksek frekans içeriğine dokunulmaz.
2. Üç tip gerçekçi gürültü, hedef giriş SNR'ına ölçeklenip eklenir:
   taban kayması (solunum, <0,5 Hz), şebeke girişimi (60 Hz, ABD kaydı),
   kas gürültüsü (EMG, geniş bant 10–150 Hz).
3. Butterworth (iki derece) ve dalgacık eşikleme karşılaştırılır.
Not: Referans 40 Hz üstü bileşen de içerdiğinden bant geçiren filtre gürültüsüz
sinyali de biraz bozar; bu, gerçek bir ödünleşimdir ve metriklere yansır.
"""
import numpy as np
import pandas as pd
import pywt
from scipy.signal import butter, medfilt, sosfiltfilt

from src.common.config import SEED
from src.common.metrics import dtw_distance, snr_db, spectral_convergence
from src.m1_signal.data import load_record
from src.m1_signal.preprocess import FS, POST, PRE, bandpass, mlii

CLEAN_RECORDS = ["100", "103", "117"]
SEGMENT = (10 * FS, 130 * FS)       # 2 dakikalık bölüm
INPUT_SNRS = [0, 6, 12]
NOISE_TYPES = ["Taban kayması", "Şebeke (60 Hz)", "Kas (EMG)", "Karışık"]
DTW_BEATS = 20
DTW_BAND = 36                       # 100 ms Sakoe–Chiba bandı


def remove_baseline(x: np.ndarray) -> np.ndarray:
    """İki aşamalı medyan filtre (200 ms + 600 ms) ile taban kaymasını çıkarır."""
    base = medfilt(medfilt(x, int(0.2 * FS) | 1), int(0.6 * FS) | 1)
    return x - base


def clean_reference(record: str):
    """Temiz bir kaydın MLII segmentini ve pencereye sığan R tepe indekslerini döndürür."""
    signal, ann = load_record(record)
    x = remove_baseline(mlii(signal))[SEGMENT[0]:SEGMENT[1]]
    r = np.asarray(ann.sample) - SEGMENT[0]
    r = r[(r - PRE >= 0) & (r + POST <= len(x))]
    return x, r


def make_noise(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Belirtilen türde yapay gürültü üretir.

    Taban kayması: 0,1–0,4 Hz sinüsler; şebeke: 60 Hz + 120 Hz harmonik;
    kas: 10–150 Hz bant geçiren beyaz gürültü; karışık: ilk üçünün
    standartlaştırılmış toplamı.
    """
    t = np.arange(n) / FS
    if kind == "Taban kayması":
        f = rng.uniform(0.1, 0.4, size=3)
        return sum(np.sin(2 * np.pi * fi * t + rng.uniform(0, 2 * np.pi)) for fi in f)
    if kind == "Şebeke (60 Hz)":
        return (np.sin(2 * np.pi * 60 * t + rng.uniform(0, 2 * np.pi))
                + 0.3 * np.sin(2 * np.pi * 120 * t + rng.uniform(0, 2 * np.pi)))
    if kind == "Kas (EMG)":
        sos = butter(4, [10, 150], btype="bandpass", fs=FS, output="sos")
        return sosfiltfilt(sos, rng.normal(size=n))
    parts = [make_noise(k, n, rng) for k in NOISE_TYPES[:3]]
    return sum(p / p.std() for p in parts)


def add_noise(x, kind, snr, rng):
    """Gürültüyü, giriş SNR'si tam olarak `snr` dB olacak biçimde ölçekleyip ekler."""
    noise = make_noise(kind, len(x), rng)
    scale = np.sqrt(np.mean(x ** 2) / (np.mean(noise ** 2) * 10 ** (snr / 10)))
    return x + scale * noise


def wavelet_denoise(x: np.ndarray, wavelet: str = "db4", level: int = 8) -> np.ndarray:
    """Dalgacık eşikleme: A8 (≈0–0,7 Hz) sıfırlanır (taban kayması), D1–D4
    (≈11–180 Hz) evrensel eşikle yumuşak eşiklenir: λ = σ√(2 ln N),
    σ = medyan(|D1|)/0,6745 (Donoho–Johnstone)."""
    coeffs = pywt.wavedec(x, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    lam = sigma * np.sqrt(2 * np.log(len(x)))
    coeffs[0] = np.zeros_like(coeffs[0])
    for k in range(1, 5):
        coeffs[-k] = pywt.threshold(coeffs[-k], lam, mode="soft")
    return pywt.waverec(coeffs, wavelet)[:len(x)]


METHODS = {
    "Filtresiz (gürültülü)": lambda x: x,
    "Butterworth 0,5–40 Hz, 4. derece": lambda x: bandpass(x, order=4),
    "Butterworth 0,5–40 Hz, 2. derece": lambda x: bandpass(x, order=2),
    "Dalgacık eşikleme (db4)": wavelet_denoise,
}


def beat_dtw(ref, est, r_peaks) -> float:
    """Seçili atımlar üzerinde referans ile tahmin arasındaki ortalama DTW uzaklığı."""
    return float(np.mean([dtw_distance(ref[p - PRE:p + POST], est[p - PRE:p + POST],
                                       band=DTW_BAND) for p in r_peaks]))


def evaluate_filters() -> pd.DataFrame:
    """Her kayıt × gürültü türü × giriş SNR × yöntem için filtreleri karşılaştırır.

    Çıkış SNR, spektral yakınsama ve atım bazlı DTW hesaplanır; gürültü
    SEED'li bir üreteçle eklendiği için sonuçlar tekrarlanabilir.
    """
    rng = np.random.default_rng(SEED)
    rows = []
    for rec in CLEAN_RECORDS:
        ref, r_peaks = clean_reference(rec)
        dtw_peaks = r_peaks[np.linspace(1, len(r_peaks) - 2, DTW_BEATS).astype(int)]
        for kind in NOISE_TYPES:
            for snr_in in INPUT_SNRS:
                noisy = add_noise(ref, kind, snr_in, rng)
                for method, fn in METHODS.items():
                    est = fn(noisy)
                    rows.append({"kayıt": rec, "gürültü": kind, "giriş SNR (dB)": snr_in,
                                 "yöntem": method,
                                 "çıkış SNR (dB)": snr_db(ref, est),
                                 "spektral yakınsama": spectral_convergence(ref, est, FS),
                                 "DTW (mV)": beat_dtw(ref, est, dtw_peaks)})
        # Gürültüsüz girişte filtrenin sinyale verdiği bozulma (alt sınır)
        for method, fn in METHODS.items():
            if method.startswith("Filtresiz"):
                continue
            est = fn(ref)
            rows.append({"kayıt": rec, "gürültü": "Yok (yalnızca bozulma)",
                         "giriş SNR (dB)": np.inf, "yöntem": method,
                         "çıkış SNR (dB)": snr_db(ref, est),
                         "spektral yakınsama": spectral_convergence(ref, est, FS),
                         "DTW (mV)": beat_dtw(ref, est, dtw_peaks)})
    return pd.DataFrame(rows)
