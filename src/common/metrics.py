"""Problem türüne özgü değerlendirme metrikleri."""
import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, log_loss,
                             mean_absolute_error,
                             mean_absolute_percentage_error,
                             precision_recall_curve, precision_score, r2_score,
                             recall_score, roc_auc_score, root_mean_squared_error)


def regression_metrics(y_true, pred, n_features: int) -> dict:
    """Regresyon metrikleri (orijinal ölçekte).

    Düzeltilmiş R² = 1 − (1 − R²)(n − 1)/(n − p − 1); p modelin girdi
    öznitelik sayısıdır. RMSLE, log ölçekteki RMSE'dir (göreli hata).
    """
    n = len(y_true)
    r2 = r2_score(y_true, pred)
    return {
        "RMSE": root_mean_squared_error(y_true, pred),
        "MAE": mean_absolute_error(y_true, pred),
        "MAPE (%)": 100 * mean_absolute_percentage_error(y_true, pred),
        "R²": r2,
        "Düzeltilmiş R²": 1 - (1 - r2) * (n - 1) / (n - n_features - 1),
        "RMSLE": root_mean_squared_error(np.log1p(y_true), np.log1p(pred)),
    }


def rmsle(y_true, pred) -> float:
    """Log ölçeğinde RMSE (RMSLE); negatif tahminler log1p öncesi 0'a kırpılır."""
    return root_mean_squared_error(np.log1p(y_true), np.log1p(np.clip(pred, 0, None)))


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """İkili sınıflandırma metrikleri.

    Eşikten bağımsız: ROC-AUC, PR-AUC (average precision), Log-Loss.
    Eşiğe bağlı: Precision, Recall, F1.
    """
    pred = (proba >= threshold).astype(int)
    return {
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
        "Log-Loss": log_loss(y_true, np.clip(proba, 1e-15, 1 - 1e-15)),
        "Eşik": threshold,
    }


def prior_correct(proba, original_ratio: float, resampled_ratio: float):
    """Yeniden örnekleme (SMOTE) sonrası olasılıkları gerçek sınıf oranına çeker.

    Bayes kuralına göre sonsal odds = olabilirlik oranı × öncül odds. SMOTE
    yalnızca öncül odds'u (pozitif/negatif oranı) değiştirir; sentetik
    örneklerin sınıf-koşullu dağılımı koruduğu varsayımıyla düzeltme:

        odds_gerçek = odds_model × (r_orijinal / r_SMOTE)

    Dönüşüm monotondur: sıralama (ROC-AUC, PR-AUC) ve eşik sırası değişmez,
    yalnızca olasılıkların ölçeği (dolayısıyla Log-Loss) düzelir.
    """
    proba = np.clip(proba, 1e-15, 1 - 1e-15)
    odds = proba / (1 - proba) * (original_ratio / resampled_ratio)
    return odds / (1 + odds)


def best_f1_threshold(y_true, proba) -> float:
    """F1'i en yüksek yapan karar eşiği.

    Test verisine bakmamak için eğitim setindeki out-of-fold (çapraz
    doğrulama) olasılıkları üzerinde çağrılmalıdır.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    # precision/recall dizileri eşik dizisinden bir eleman uzundur.
    return float(thresholds[np.argmax(f1[:-1])])


def time_series_metrics(y_true, pred, y_prev, mase_scale: float) -> dict:
    """Zaman serisi metrikleri.

    MASE  = MAE / (eğitim dönemindeki mevsimsel naif MAE'si); < 1 ise naiften iyi.
    sMAPE = 100/n · Σ 2|y − ŷ| / (|y| + |ŷ|)
    Yön doğruluğu = sign(ŷₜ − yₜ₋₁) = sign(yₜ − yₜ₋₁) olan günlerin oranı
                   (dünkü gerçekleşmeye göre artış/azalış yönünü bilme).
    """
    y_true, pred, y_prev = map(np.asarray, (y_true, pred, y_prev))
    err = y_true - pred
    return {
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(np.mean(np.abs(err))),
        "MASE": float(np.mean(np.abs(err)) / mase_scale),
        "sMAPE (%)": float(100 * np.mean(2 * np.abs(err) / (np.abs(y_true) + np.abs(pred)))),
        "Yön doğruluğu (%)": float(100 * np.mean(np.sign(pred - y_prev) == np.sign(y_true - y_prev))),
    }


# --------------------------------------------------------------------------- #
# Sinyal kalitesi metrikleri (Modül 1 – filtre değerlendirmesi)
# --------------------------------------------------------------------------- #
def snr_db(reference, estimate) -> float:
    """SNR = 10·log10( Σ x² / Σ (x − x̂)² ); x temiz referans, x̂ filtre çıktısı."""
    reference, estimate = np.asarray(reference), np.asarray(estimate)
    return float(10 * np.log10(np.sum(reference ** 2) / np.sum((reference - estimate) ** 2)))


def spectral_convergence(reference, estimate, fs: float, nperseg: int = 512) -> float:
    """Spektral yakınsama = ‖ |S(x)| − |S(x̂)| ‖_F / ‖ |S(x)| ‖_F  (S: STFT).
    0 = genlik spektrumları aynı; küçük daha iyi."""
    from scipy.signal import stft

    _, _, a = stft(reference, fs=fs, nperseg=nperseg)
    _, _, b = stft(estimate, fs=fs, nperseg=nperseg)
    return float(np.linalg.norm(np.abs(a) - np.abs(b)) / np.linalg.norm(np.abs(a)))


def dtw_distance(a, b, band: int | None = None) -> float:
    """Dinamik Zaman Bükmesi (DTW) uzaklığı, mutlak fark maliyeti.

    Ters köşegenler boyunca vektörel dinamik programlama:
        D[i, j] = |aᵢ − bⱼ| + min(D[i−1, j−1], D[i−1, j], D[i, j−1]).
    `band`: Sakoe–Chiba bandı (|i − j| ≤ band); patolojik bükmeleri engeller.
    Çıktı yol uzunluğuna değil dizi uzunluğuna (n + m) bölünerek normalize edilir.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n, m = len(a), len(b)
    cost = np.abs(a[:, None] - b[None, :])
    if band is not None:
        i, j = np.indices((n, m))
        cost[np.abs(i - j) > band] = np.inf
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for k in range(2, n + m + 1):                 # k = i + j (1 tabanlı indeks)
        i = np.arange(max(1, k - m), min(n, k - 1) + 1)
        j = k - i
        D[i, j] = cost[i - 1, j - 1] + np.minimum(np.minimum(D[i - 1, j - 1], D[i - 1, j]),
                                                  D[i, j - 1])
    return float(D[n, m] / (n + m))
