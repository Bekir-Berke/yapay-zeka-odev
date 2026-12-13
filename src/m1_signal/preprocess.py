"""Modül 1 ön işleme: filtreleme, vuru pencereleme, FFT/Wavelet öznitelikleri.

Görev: MIT-BIH'teki her kalp atımını AAMI EC57 sınıflarından birine atamak
(N: normal, S: supraventriküler ektopik, V: ventriküler ektopik, F: füzyon).

Hasta-arası (inter-patient) protokol – de Chazal vd. (2004):
DS1 kayıtları eğitim, DS2 kayıtları test. Aynı hastanın atımları iki tarafta
birden bulunmaz; rastgele atım bölmesi aynı hastanın neredeyse aynı atımlarını
test setine sızdırır ve sonuçları yapay olarak şişirir.
Pacemaker'lı 4 kayıt (102, 104, 107, 217) standart olarak dışlanır.
"""
import numpy as np
import pywt
from scipy.signal import butter, sosfiltfilt
from scipy.stats import kurtosis, skew

from src.m1_signal.data import load_record

FS = 360
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
       "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
       "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]
CLASSES = ["N", "S", "V", "F"]
AAMI = {**dict.fromkeys("NLRej", "N"), **dict.fromkeys("AaJS", "S"),
        **dict.fromkeys("VE", "V"), "F": "F"}
# RR aralıkları için bütün atım işaretleri (Q sınıfı dahil) kullanılır.
BEAT_SYMBOLS = set("NLRejAaJSVEF/fQ")

PRE, POST = 90, 162            # R tepesinden 250 ms önce, 450 ms sonra → 252 örnek (0,7 s)
BAND = (0.5, 40.0)             # taban kayması (<0,5 Hz) ve şebeke/kas gürültüsü (>40 Hz) dışarıda
FFT_BANDS = [(0.5, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 40)]
WAVELET, WAVELET_LEVEL = "db4", 4
RR_FEATURES = ["rr_pre", "rr_post", "rr_local", "rr_uzun", "rr_pre/local", "rr_pre/uzun",
               "rr_post/pre"]


def bandpass(x: np.ndarray, low=BAND[0], high=BAND[1], order: int = 4, fs: int = FS):
    """Butterworth bant geçiren filtre, sıfır fazlı (ileri-geri, sosfiltfilt).

    İleri-geri uygulama faz kaymasını sıfırlar (QRS konumu kaymaz) ve etkin
    derece 2×order olur. Nedensel değildir: çevrimdışı analiz için uygundur,
    gerçek zamanlı cihazda tek yönlü filtre ve gecikme düzeltmesi gerekir.
    """
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def mlii(signal) -> np.ndarray:
    """MLII derivasyonu (kayıt 114'te ikinci kanalda)."""
    return signal.p_signal[:, signal.sig_name.index("MLII")]


def load_beats(records, filtered: bool = True) -> dict:
    """Kayıtlardan atım pencerelerini, RR özniteliklerini ve etiketleri çıkarır.

    R tepesi konumları uzman etiketlerinden alınır (QRS dedektörü hatası
    değerlendirme dışında bırakılır – raporda belirtilmeli).
    """
    out = {"beats": [], "rr": [], "y": [], "record": []}
    for rec in records:
        signal, ann = load_record(rec)
        x = mlii(signal)
        x = bandpass(x) if filtered else x - np.median(x)
        sample = np.asarray(ann.sample)
        symbol = np.asarray(ann.symbol)
        is_beat = np.isin(symbol, list(BEAT_SYMBOLS))
        r_pos, r_sym = sample[is_beat], symbol[is_beat]
        rr = np.diff(r_pos) / FS                     # rr[i] = R[i+1] − R[i] (saniye)
        for i in range(1, len(r_pos) - 1):
            cls = AAMI.get(r_sym[i])
            p = r_pos[i]
            if cls is None or p - PRE < 0 or p + POST > len(x):
                continue
            pre, post = rr[i - 1], rr[i]
            # Hastanın kendi ritmine göre normalize etmek için iki geçmiş ortalama
            # (yalnızca geçmiş atımlar → nedensel): son 10 ve son 300 RR aralığı.
            local = rr[max(0, i - 10):i].mean()
            long = rr[max(0, i - 300):i].mean()
            window = x[p - PRE:p + POST]
            out["beats"].append(window - np.median(window))
            out["rr"].append([pre, post, local, long, pre / local, pre / long, post / pre])
            out["y"].append(CLASSES.index(cls))
            out["record"].append(rec)
    return {"beats": np.asarray(out["beats"], dtype=np.float32),
            "rr": np.asarray(out["rr"], dtype=np.float32),
            "y": np.asarray(out["y"]), "record": np.asarray(out["record"])}


# --------------------------------------------------------------------------- #
# El yapımı öznitelikler (Random Forest için)
# --------------------------------------------------------------------------- #
def fft_band_powers(beats: np.ndarray):
    """Hann pencereli FFT ile her frekans bandındaki log güç ve göreli güç."""
    win = np.hanning(beats.shape[1])
    spec = np.abs(np.fft.rfft(beats * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(beats.shape[1], 1 / FS)
    powers = np.stack([spec[:, (freqs >= lo) & (freqs < hi)].sum(axis=1)
                       for lo, hi in FFT_BANDS], axis=1)
    total = powers.sum(axis=1, keepdims=True) + 1e-12
    names = [f"fft_{lo:g}-{hi:g}Hz" for lo, hi in FFT_BANDS]
    return (np.hstack([np.log(powers + 1e-12), powers / total]),
            [f"{n} (log güç)" for n in names] + [f"{n} (oran)" for n in names])


def wavelet_features(beats: np.ndarray):
    """db4, 4 seviye ayrık dalgacık dönüşümü.

    360 Hz'te seviyeler yaklaşık: D1 90–180, D2 45–90, D3 22–45, D4 11–22 Hz,
    A4 0–11 Hz. A4 katsayıları atımın düşük çözünürlüklü biçimidir (morfoloji);
    her seviyenin log enerjisi spektral içerik özetidir.
    """
    coeffs = pywt.wavedec(beats, WAVELET, level=WAVELET_LEVEL, axis=1)
    labels = ["A4", "D4", "D3", "D2", "D1"]
    energies = np.stack([np.log((c ** 2).sum(axis=1) + 1e-12) for c in coeffs], axis=1)
    approx = coeffs[0]
    return (np.hstack([approx, energies]),
            [f"wav_A4_k{j}" for j in range(approx.shape[1])]
            + [f"wav_{l} (log enerji)" for l in labels])


def morphology_features(beats: np.ndarray):
    """R genliği, QRS tepe-tepe ve aralığı, çarpıklık ve basıklık gibi morfoloji öznitelikleri."""
    qrs = beats[:, PRE - 18:PRE + 18]             # R çevresinde ±50 ms
    feats = np.stack([
        beats[:, PRE], beats.max(axis=1), beats.min(axis=1),
        qrs.max(axis=1) - qrs.min(axis=1),
        (np.argmax(qrs, axis=1) - np.argmin(qrs, axis=1)) / FS * 1000,
        skew(beats, axis=1), kurtosis(beats, axis=1),
    ], axis=1)
    return feats, ["morf_R genliği", "morf_maks", "morf_min", "morf_QRS tepe-tepe",
                   "morf_QRS tepe aralığı (ms)", "morf_çarpıklık", "morf_basıklık"]


def handcrafted(beats: np.ndarray, rr: np.ndarray):
    """FFT bant gücü, wavelet, morfoloji ve RR özniteliklerini tek matriste birleştirir."""
    parts = [fft_band_powers(beats), wavelet_features(beats), morphology_features(beats)]
    X = np.hstack([p[0] for p in parts] + [rr])
    names = sum((p[1] for p in parts), []) + RR_FEATURES
    return X.astype(np.float32), names


def feature_group(name: str) -> str:
    """Öznitelik adını grup permütasyonu için ait olduğu gruba eşler."""
    if name.startswith("fft_"):
        return "FFT bant gücü"
    if name.startswith("wav_A4_k"):
        return "Wavelet A4 (morfoloji)"
    if name.startswith("wav_"):
        return "Wavelet enerji"
    if name.startswith("morf_"):
        return "Morfoloji"
    return "RR aralıkları"


def band_stop(beats: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Atımlardan [lo, hi) Hz bandını FFT'de sıfırlayarak çıkarır (bant örtme)."""
    spec = np.fft.rfft(beats, axis=1)
    freqs = np.fft.rfftfreq(beats.shape[1], 1 / FS)
    spec[:, (freqs >= lo) & (freqs < hi)] = 0
    return np.fft.irfft(spec, n=beats.shape[1], axis=1).astype(np.float32)
