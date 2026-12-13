"""Modül 3 ön işleme.

İki aşama vardır:

1. `clean()` – satır bazında, veriden parametre öğrenmeyen dönüşümler.
   Her satır yalnızca kendi değerlerine bakarak dönüştüğü için train/test
   ayrımından önce uygulanması sızıntı yaratmaz.

2. `build_preprocessor()` – veriden parametre öğrenen adımlar (imputer,
   kırpma sınırları, encoder, scaler). Bunlar pipeline içinde durur ve
   çapraz doğrulamanın her katında yalnızca o katın eğitim kısmına fit edilir.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src.common.config import SEED

NUMERIC = ["age", "balance", "day_of_month", "campaign", "pdays", "previous"]
BINARY = ["prev_contacted"]
ONE_HOT = ["marital", "education", "default", "housing", "loan", "contact", "poutcome"]
# 12 seviyeli kategoriler: one-hot 24 seyrek sütun üretirdi; target encoding
# her birini tek, anlamlı bir sayıya (sınıf-koşullu ortalama) indirger.
TARGET_ENC = ["job", "month"]
FEATURES = NUMERIC + BINARY + ONE_HOT + TARGET_ENC


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Satır bazında temizlik; (X, y) döndürür."""
    df = df.copy()
    y = (df.pop("y") == "yes").astype(int)

    # Görüşme süresi görüşme bitince öğrenilir; tahmin anında yoktur (sızıntı).
    df = df.drop(columns="duration")
    # UCI sürümündeki ad yanıltıcı: değerler 1–31, yani ayın günü.
    df = df.rename(columns={"day_of_week": "day_of_month"})

    # pdays = -1 "daha önce aranmadı" anlamına gelen bir koddur, gün sayısı değil.
    # Doğrusal modeller -1'i sayı sanmasın diye ayrı bir bayrak çıkarılır.
    df["prev_contacted"] = (df["pdays"] != -1).astype(int)
    df["pdays"] = df["pdays"].where(df["prev_contacted"] == 1, 0)

    # Yapısal boşluklar: değer bilinmiyor değil, gerçekten yok.
    df["poutcome"] = df["poutcome"].fillna("none")      # önceki kampanya yok
    df["contact"] = df["contact"].fillna("unknown")     # iletişim kanalı kaydedilmemiş
    # job (%0,6) ve education (%4,1) gerçek eksik; pipeline içinde doldurulur.
    return df[FEATURES], y


class QuantileClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Aykırı değer baskılama (winsorizing).

    Alt/üst sınırlar eğitim verisinin yüzdeliklerinden öğrenilir; test
    verisi aynı sınırlarla kırpılır.
    """

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        """Her sütunun alt/üst yüzdelik sınırlarını yalnızca eğitim verisinden öğrenir."""
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.lower, axis=0)
        self.high_ = np.nanquantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        """Değerleri eğitimde öğrenilen sınırlara kırpar."""
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


def build_preprocessor() -> ColumnTransformer:
    """Sayısal, ikili, one-hot ve hedef kodlamalı sütunlar için ColumnTransformer.

    Çok kategorili job ve month sütunlarında TargetEncoder iç çapraz uydurma kullanır.
    """
    numeric = make_pipeline(SimpleImputer(strategy="median"),
                            QuantileClipper(0.01, 0.99),
                            StandardScaler())
    one_hot = make_pipeline(SimpleImputer(strategy="most_frequent"),
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    # TargetEncoder fit_transform sırasında iç çapraz doğrulama (cross fitting)
    # kullanır: bir satırın kodu, o satırın kendi hedef değeri görülmeden hesaplanır.
    target = make_pipeline(SimpleImputer(strategy="most_frequent"),
                           TargetEncoder(target_type="binary", random_state=SEED),
                           StandardScaler())
    return ColumnTransformer(
        [("num", numeric, NUMERIC),
         ("bin", "passthrough", BINARY),
         ("ohe", one_hot, ONE_HOT),
         ("te", target, TARGET_ENC)],
        verbose_feature_names_out=False,
    )
