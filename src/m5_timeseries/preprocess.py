"""Modül 5 ön işleme: günlük seri, takvim/hava öznitelikleri, durağanlık testleri,
mevsimsellik ayrıştırma ve kayan pencere.

Görev: ertesi günün ortalama elektrik yükünü (GW) tahmin etmek (1 adım ileri).
Hedef günün sıcaklığı "bilinen hava tahmini" olarak kullanılır; gerçekleşen
sıcaklık mükemmel tahmin varsayımıdır (raporda belirtilmeli).
"""
import warnings

import holidays
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.stattools import adfuller, kpss

from src.m5_timeseries import data

TRAIN_END = "2018-12-31"
TEST_START, TEST_END = "2019-01-01", "2019-12-31"
STRESS_START, STRESS_END = "2020-01-01", "2020-09-30"  # COVID dönemi: ayrı stres testi
SEASON = 7  # haftalık mevsimsellik
EXOG = ["hdd", "cdd", "holiday", "xmas", "fourier_s1", "fourier_c1", "fourier_s2", "fourier_c2"]


def build_daily() -> pd.DataFrame:
    """Saatlik yükü yerel saate çevirip günlük ortalamaya indirger, hava ve takvim ekler."""
    hourly = data.load_hourly()
    local = hourly["utc_timestamp"].dt.tz_convert("Europe/Berlin")
    # Tek eksik saat (seri başı) komşularından doğrusal doldurulur.
    load = hourly["load_mw"].interpolate(limit_direction="both")
    daily = load.groupby(local.dt.date).agg(["mean", "count"])
    daily = daily[daily["count"] >= 20]  # son günün yalnızca 2 saati var
    df = pd.DataFrame({"load": daily["mean"].to_numpy() / 1000},  # GW
                      index=pd.DatetimeIndex(daily.index, name="date")).asfreq("D")

    weather = data.load_weather()
    df["temp"] = weather.mean(axis=1).reindex(df.index)
    # Isıtma/soğutma derece-günleri: yük–sıcaklık ilişkisi V biçimlidir;
    # doğrusal modeller için iki parçalı doğrusal terim.
    df["hdd"] = np.maximum(0, 15.5 - df["temp"])
    df["cdd"] = np.maximum(0, df["temp"] - 22.0)

    de_holidays = holidays.Germany(years=range(2015, 2021))
    df["holiday"] = df.index.map(lambda d: d in de_holidays).astype(float)
    df["xmas"] = ((df.index.month == 12) & (df.index.day >= 24)
                  | (df.index.month == 1) & (df.index.day <= 1)).astype(float)
    df["dow"] = df.index.dayofweek
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    # Yıllık mevsimsellik SARIMA'nın 365 gecikmeli mevsimsel terimiyle değil,
    # Fourier terimleriyle temsil edilir (deterministik, sızıntısız).
    t = 2 * np.pi * df.index.dayofyear / 365.25
    for k in (1, 2):
        df[f"fourier_s{k}"] = np.sin(k * t)
        df[f"fourier_c{k}"] = np.cos(k * t)
    return df


def split(df):
    """Kronolojik bölme: eğitim (≤2018), test (2019) ve stres testi (Ocak–Eylül 2020)."""
    return (df.loc[:TRAIN_END], df.loc[TEST_START:TEST_END], df.loc[STRESS_START:STRESS_END])


def stationarity_table(y: pd.Series) -> pd.DataFrame:
    """ADF (H₀: birim kök var) ve KPSS (H₀: durağan) – ikisi birlikte yorumlanır."""
    series = {
        "Düzey": y,
        "1. fark (Δ)": y.diff(),
        f"Mevsimsel fark (Δ{SEASON})": y.diff(SEASON),
        f"Δ ve Δ{SEASON}": y.diff(SEASON).diff(),
    }
    rows = {}
    for name, s in series.items():
        s = s.dropna()
        adf_stat, adf_p, lags, *_ = adfuller(s, autolag="AIC")
        with warnings.catch_warnings():
            # KPSS p-değeri tablo sınırlarında [0,01; 0,10] kırpılır; uyarı bunu bildirir.
            warnings.simplefilter("ignore")
            kpss_stat, kpss_p, *_ = kpss(s, regression="c", nlags="auto")
        rows[name] = {"ADF istatistiği": adf_stat, "ADF p": adf_p, "ADF gecikme": lags,
                      "KPSS istatistiği": kpss_stat, "KPSS p": kpss_p,
                      "Karar": "durağan" if adf_p < 0.05 and kpss_p > 0.05 else
                               "durağan değil" if adf_p >= 0.05 and kpss_p <= 0.05 else
                               "çelişkili (trend/mevsim etkisi)"}
    return pd.DataFrame(rows).T


def decompose(y: pd.Series):
    """MSTL: trend + haftalık + yıllık mevsimsellik + kalıntı (STL'in çoklu mevsimsel hali).

    Mevsimsellik gücü F = max(0, 1 − Var(R) / Var(S + R))  (Wang, Smith & Hyndman, 2006).
    """
    res = MSTL(y, periods=(7, 365)).fit()
    seasonal = res.seasonal
    strength = {}
    for col in seasonal.columns:
        strength[col] = max(0.0, 1 - res.resid.var() / (seasonal[col] + res.resid).var())
    strength["trend"] = max(0.0, 1 - res.resid.var() / (res.trend + res.resid).var())
    return res, strength


# --------------------------------------------------------------------------- #
# Kayan pencere (derin öğrenme girdileri)
# --------------------------------------------------------------------------- #
SEQ_FEATURES = ["load", "temp", "holiday", "xmas", "dow_sin", "dow_cos"]
NEXT_FEATURES = ["temp", "holiday", "xmas", "dow_sin", "dow_cos"]
SCALED = ["load", "temp"]


class Scaler:
    """Ortalama/standart sapma ölçekleme; yalnızca eğitim satırlarından öğrenilir."""

    def fit(self, df):
        """Ölçekleme sütunlarının ortalama ve std'sini yalnızca verilen (eğitim) dönemden öğrenir."""
        self.mean_ = df[SCALED].mean()
        self.std_ = df[SCALED].std()
        return self

    def transform(self, df):
        """Eğitimde öğrenilen istatistiklerle z-ölçekleme uygular."""
        df = df.copy()
        df[SCALED] = (df[SCALED] - self.mean_) / self.std_
        return df

    def inverse_load(self, values):
        """Ölçeklenmiş yük tahminlerini GW birimine geri çevirir."""
        return values * self.std_["load"] + self.mean_["load"]


def make_windows(df_scaled: pd.DataFrame, targets: pd.DatetimeIndex, window: int):
    """Her hedef gün t için: geçmiş pencere [t−W, t−1] ve hedef günün bilinen öznitelikleri.

    Pencere yalnızca t'den önceki gerçekleşmiş değerleri içerir (geleceğe bakış yok).
    """
    pos = df_scaled.index.get_indexer(targets)
    assert (pos >= window).all(), "pencere için yeterli geçmiş yok"
    seq_values = df_scaled[SEQ_FEATURES].to_numpy(dtype=np.float32)
    next_values = df_scaled[NEXT_FEATURES].to_numpy(dtype=np.float32)
    X_seq = np.stack([seq_values[p - window:p] for p in pos])
    X_next = next_values[pos]
    y = df_scaled["load"].to_numpy(dtype=np.float32)[pos]
    return X_seq, X_next, y
