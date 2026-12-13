"""Modül 6 – Panel veri: Dünya Bankası Dünya Kalkınma Göstergeleri (WDI).

38 OECD ülkesi × 2000–2023 yılları; büyüme regresyonunda klasik olarak
kullanılan makroekonomik göstergeler. Hedef değişken modelleme aşamasında
seçilecek (ör. kişi başı GSYH büyümesi).
Kaynak: https://databank.worldbank.org/source/world-development-indicators
"""
import pandas as pd

from src.common.config import raw_dir

COUNTRIES = [
    "AUS", "AUT", "BEL", "CAN", "CHL", "COL", "CRI", "CZE", "DNK", "EST",
    "FIN", "FRA", "DEU", "GRC", "HUN", "ISL", "IRL", "ISR", "ITA", "JPN",
    "KOR", "LVA", "LTU", "LUX", "MEX", "NLD", "NZL", "NOR", "POL", "PRT",
    "SVK", "SVN", "ESP", "SWE", "CHE", "TUR", "GBR", "USA",
]
INDICATORS = {
    "NY.GDP.PCAP.KD.ZG": "gdp_pc_growth",      # kişi başı GSYH büyümesi (%)
    "NY.GDP.PCAP.KD": "gdp_pc",                # kişi başı GSYH (sabit 2015 $)
    "NE.GDI.TOTL.ZS": "investment_gdp",        # brüt sermaye oluşumu (% GSYH)
    "NE.TRD.GNFS.ZS": "trade_gdp",             # dış ticaret (% GSYH)
    "FP.CPI.TOTL.ZG": "inflation",             # TÜFE enflasyonu (%)
    "SP.POP.GROW": "pop_growth",               # nüfus artışı (%)
    "NE.CON.GOVT.ZS": "gov_consumption_gdp",   # kamu tüketimi (% GSYH)
    "BX.KLT.DINV.WD.GD.ZS": "fdi_gdp",         # doğrudan yabancı yatırım (% GSYH)
    "SL.UEM.TOTL.ZS": "unemployment",          # işsizlik (%; ILO modellemesi)
    "SP.DYN.LE00.IN": "life_expectancy",       # doğumda yaşam beklentisi
    "SE.SEC.ENRR": "secondary_enrollment",     # ortaöğretim brüt okullaşma (%)
    "SP.URB.TOTL.IN.ZS": "urban_pop",          # kentsel nüfus (%)
}
YEARS = range(2000, 2024)

DATA_DIR = raw_dir("m6_panel")
FILE = DATA_DIR / "wdi_oecd_panel.csv"


def download() -> None:
    """Dünya Bankası WDI göstergelerini seçilen ülke ve yıllar için indirir (varsa atlar)."""
    if FILE.exists():
        print(f"[m6] WDI paneli zaten mevcut: {FILE}")
        return
    import wbgapi as wb

    print(f"[m6] Dünya Bankası WDI indiriliyor ({len(COUNTRIES)} ülke, "
          f"{len(INDICATORS)} gösterge)")
    wide = wb.data.DataFrame(list(INDICATORS), economy=COUNTRIES, time=YEARS,
                             columns="series", numericTimeKeys=True)
    panel = (wide.rename(columns=INDICATORS)
                 .reset_index()
                 .rename(columns={"economy": "country", "time": "year"})
                 .sort_values(["country", "year"]))
    names = {row["id"]: row["value"] for row in wb.economy.list(COUNTRIES)}
    panel.insert(1, "country_name", panel["country"].map(names))
    panel.to_csv(FILE, index=False)


def load() -> pd.DataFrame:
    """Ham WDI panelini okur."""
    return pd.read_csv(FILE)
