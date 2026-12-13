"""Modül 5 – Zaman serisi: Almanya ulusal elektrik yükü + sıcaklık.

Hedef: Almanya'nın saatlik gerçekleşen elektrik yükü (MW), 2015–2020,
ENTSO-E Transparency verisinden derlenmiş Open Power System Data paketi.
Dışsal değişken: Open-Meteo arşivinden (ERA5) 5 büyük şehrin günlük
ortalama sıcaklığı.

Kaynaklar:
- https://data.open-power-system-data.org/time_series/2020-10-06/
- https://open-meteo.com/en/docs/historical-weather-api

Not: Türkiye verisi (EPİAŞ Şeffaflık Platformu) artık hesapla kimlik
doğrulaması istediği için hesap gerektirmeyen bu kaynak seçildi.
"""
import pandas as pd
import requests

from src.common.config import raw_dir

OPSD_URL = ("https://data.open-power-system-data.org/time_series/2020-10-06/"
            "time_series_60min_singleindex.csv")
LOAD_COL = "DE_load_actual_entsoe_transparency"
START, END = "2015-01-01", "2020-09-30"

CITIES = {  # enlem, boylam
    "Berlin": (52.52, 13.41),
    "Hamburg": (53.55, 9.99),
    "Munich": (48.14, 11.58),
    "Cologne": (50.94, 6.96),
    "Frankfurt": (50.11, 8.68),
}

DATA_DIR = raw_dir("m5_timeseries")
LOAD_FILE = DATA_DIR / "de_load_hourly.csv"
WEATHER_FILE = DATA_DIR / "de_temperature_daily.csv"


def _download_load() -> None:
    if LOAD_FILE.exists():
        print(f"[m5] Elektrik yükü zaten mevcut: {LOAD_FILE}")
        return
    print("[m5] OPSD saatlik yük indiriliyor (~130 MB, yalnızca DE sütunu saklanır)")
    df = pd.read_csv(OPSD_URL, usecols=["utc_timestamp", LOAD_COL],
                     parse_dates=["utc_timestamp"])
    df = df.rename(columns={LOAD_COL: "load_mw"})
    df.to_csv(LOAD_FILE, index=False)


def _download_weather() -> None:
    if WEATHER_FILE.exists():
        print(f"[m5] Sıcaklık verisi zaten mevcut: {WEATHER_FILE}")
        return
    print("[m5] Open-Meteo sıcaklık verisi indiriliyor")
    frames = []
    for city, (lat, lon) in CITIES.items():
        resp = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={"latitude": lat, "longitude": lon, "start_date": START,
                    "end_date": END, "daily": "temperature_2m_mean",
                    "timezone": "Europe/Berlin"},
            timeout=60,
        )
        resp.raise_for_status()
        daily = resp.json()["daily"]
        frames.append(pd.DataFrame({"date": daily["time"],
                                    city: daily["temperature_2m_mean"]})
                      .set_index("date"))
    pd.concat(frames, axis=1).to_csv(WEATHER_FILE)


def download() -> None:
    """OPSD yük verisini ve Open-Meteo hava durumunu indirir."""
    _download_load()
    _download_weather()


def load_hourly() -> pd.DataFrame:
    """Saatlik OPSD yük verisini okur."""
    return pd.read_csv(LOAD_FILE, parse_dates=["utc_timestamp"])


def load_weather() -> pd.DataFrame:
    """Günlük hava durumu verisini tarih indeksiyle okur."""
    return pd.read_csv(WEATHER_FILE, parse_dates=["date"], index_col="date")
