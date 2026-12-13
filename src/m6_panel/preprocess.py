"""Modül 6 ön işleme (Dünya Bankası WDI paneli).

Model: kişi başı GSYH büyümesi (yıllık %) ~ makroekonomik göstergeler.

Sızıntı önlemleri:
- Train/test ayrımı zamana göredir (train ≤ 2018, test ≥ 2019).
- Eksik yıllar train içinde iki yönlü (interpolasyon + kenar doldurma),
  testte yalnızca geçmişe bakarak (son gözlemi taşıma) doldurulur.
- Kırpma sınırları ve ülke ortalamaları yalnızca train verisinden öğrenilir.
"""
import numpy as np
import pandas as pd

ENTITY, TIME = "country", "year"
TARGET = "gdp_pc_growth"
REGRESSORS = [
    "log_gdp_pc_lag",        # yakınsama terimi: bir önceki yılın log kişi başı GSYH'si
    "investment_gdp",
    "log_trade_gdp",
    "inflation",
    "pop_growth",
    "gov_consumption_gdp",
    "fdi_gdp",
    "unemployment",
    "secondary_enrollment",
    "urban_pop",
    "life_expectancy",
]
FILL_COLUMNS = ["secondary_enrollment", "fdi_gdp"]  # eksik yılı olan sütunlar
WINSOR_COLUMNS = ["fdi_gdp", "inflation"]           # aşırı uç değerli sütunlar
EDGE_LIMIT = 2  # serinin başında/sonunda en fazla bu kadar yıl en yakın değerle doldurulur
TEST_START = 2019


def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Gecikmeli log GSYH ve log ticaret; ilk yıl (gecikmesi olmayan) düşer.

    Gecikme bir önceki yılın gerçekleşmiş değeridir, tahmin anında bilinir.
    """
    df = panel.sort_values([ENTITY, TIME]).copy()
    df["log_gdp_pc_lag"] = np.log(df["gdp_pc"]).groupby(df[ENTITY]).shift(1)
    df["log_trade_gdp"] = np.log(df["trade_gdp"])
    return df[df["log_gdp_pc_lag"].notna()]


def fill_two_sided(df: pd.DataFrame, columns=FILL_COLUMNS, edge_limit=EDGE_LIMIT):
    """Ülke içinde: iç boşluklar doğrusal interpolasyon, kısa kenar boşlukları
    en yakın değer. Uzun kenar boşlukları (ekstrapolasyon olurdu) boş kalır.

    Dönüş: (doldurulmuş tablo, hücre durumları: observed/interpolated/edge/missing)
    """
    df = df.sort_values([ENTITY, TIME]).copy()
    status = pd.DataFrame("observed", index=df.index, columns=columns)
    for col in columns:
        original = df[col]
        inner = original.groupby(df[ENTITY]).transform(
            lambda s: s.interpolate(method="linear", limit_area="inside"))
        edge = inner.groupby(df[ENTITY]).transform(
            lambda s: s.ffill(limit=edge_limit).bfill(limit=edge_limit))
        status.loc[original.isna() & inner.notna(), col] = "interpolated"
        status.loc[inner.isna() & edge.notna(), col] = "edge"
        status.loc[edge.isna(), col] = "missing"
        df[col] = edge
    return df, status


def fill_forward_only(history: pd.DataFrame, target: pd.DataFrame,
                      columns=FILL_COLUMNS, edge_limit=EDGE_LIMIT) -> pd.DataFrame:
    """Test satırlarını yalnızca geçmiş gözlemlerle doldurur (son gözlemi taşıma)."""
    both = pd.concat([history.assign(_t=False), target.assign(_t=True)])
    both = both.sort_values([ENTITY, TIME])
    for col in columns:
        both[col] = both.groupby(ENTITY)[col].ffill(limit=edge_limit)
    return both[both["_t"]].drop(columns="_t").loc[target.index]


class Winsorizer:
    """Uç değerleri eğitim verisinin %1 ve %99'luk dilimlerinde kırpar."""

    def __init__(self, columns=WINSOR_COLUMNS, lower=0.01, upper=0.99):
        self.columns, self.lower, self.upper = columns, lower, upper

    def fit(self, df):
        """Winsorize sınırlarını yalnızca verilen (eğitim) veriden öğrenir."""
        self.bounds_ = {c: (df[c].quantile(self.lower), df[c].quantile(self.upper))
                        for c in self.columns}
        return self

    def transform(self, df):
        """Değerleri eğitimde öğrenilen sınırlara kırpar."""
        df = df.copy()
        for c, (lo, hi) in self.bounds_.items():
            df[c] = df[c].clip(lo, hi)
        return df


def balance_report(df: pd.DataFrame) -> dict:
    """Ülke sayısı, yıl aralığı ve dengeli/dengesiz panel bilgisini özetler."""
    counts = df.groupby(ENTITY).size()
    return {
        "Ülke (N)": df[ENTITY].nunique(),
        "Yıl aralığı": f"{df[TIME].min()}–{df[TIME].max()}",
        "Gözlem": len(df),
        "Ülke başına yıl (min / max)": f"{counts.min()} / {counts.max()}",
        "Panel": "dengeli" if counts.nunique() == 1 else "dengesiz",
        "Eksik yılı olan ülkeler": ", ".join(
            f"{c} ({n})" for c, n in counts[counts < counts.max()].items()) or "—",
    }


def prepare_full(panel: pd.DataFrame):
    """Tüm örneklem (ekonometrik çıkarım için; tahmin değerlendirmesi yok)."""
    df, status = fill_two_sided(add_features(panel))
    df = Winsorizer().fit(df).transform(df)
    return df.dropna(subset=REGRESSORS + [TARGET]), status, df


def prepare_split(panel: pd.DataFrame):
    """Zamana göre train/test; tüm öğrenilen adımlar yalnızca train'den."""
    df = add_features(panel)
    train_raw, test_raw = df[df[TIME] < TEST_START], df[df[TIME] >= TEST_START]
    train, _ = fill_two_sided(train_raw)
    test = fill_forward_only(train, test_raw)
    winsor = Winsorizer().fit(train)
    train, test = winsor.transform(train), winsor.transform(test)
    return (train.dropna(subset=REGRESSORS + [TARGET]),
            test.dropna(subset=REGRESSORS + [TARGET]))


def entity_means(train: pd.DataFrame, columns) -> pd.DataFrame:
    """Ülke ortalamaları (yalnızca train)."""
    return train.groupby(ENTITY)[columns].mean()


def within_between(df: pd.DataFrame, means: pd.DataFrame, columns) -> pd.DataFrame:
    """Ülke içi sapma (within: x − x̄ᵢ) ve ülke ortalaması (between: x̄ᵢ) bileşenleri."""
    m = means.loc[df[ENTITY], columns].set_axis(df.index)
    within = (df[columns] - m).add_suffix(" (within)")
    between = m.add_suffix(" (between)")
    return pd.concat([within, between], axis=1)
