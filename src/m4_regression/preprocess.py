"""Modül 4 ön işleme (Ames Housing).

1. `clean()` – satır bazında, veriden parametre öğrenmeyen dönüşümler:
   yapısal boşlukların anlamlandırılması, sıralı (ordinal) kalite
   değişkenlerinin sayıya çevrilmesi ve yeni öznitelikler.
2. Veriden parametre öğrenen adımlar (imputer, çarpıklık dönüşümü, VIF
   seçimi, RobustScaler, encoder) pipeline içindedir ve yalnızca eğitim
   verisine fit edilir.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, RobustScaler

QUALITY = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}
ORDINAL_MAPS = {
    **{c: QUALITY for c in ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond",
                            "HeatingQC", "KitchenQual", "FireplaceQu",
                            "GarageQual", "GarageCond", "PoolQC"]},
    "BsmtExposure": {"Gd": 4, "Av": 3, "Mn": 2, "No": 1},
    "BsmtFinType1": {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1},
    "BsmtFinType2": {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1},
    "GarageFinish": {"Fin": 3, "RFn": 2, "Unf": 1},
    "Functional": {"Typ": 7, "Min1": 6, "Min2": 5, "Mod": 4, "Maj1": 3,
                   "Maj2": 2, "Sev": 1, "Sal": 0},
}
# Boşluğu "bu özellik evde yok" anlamına gelen nominal sütunlar.
STRUCTURAL_NONE = ["Alley", "Fence", "MiscFeature", "MasVnrType", "GarageType"]


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Hedefi ayırır, bilgi taşımayan sütunları atar ve alan bilgisine dayalı temizlik yapar.

    Bu adım satır bazlıdır ve veriden istatistik öğrenmez, bu yüzden
    bölmeden önce uygulanması sızıntı yaratmaz.
    """
    df = df.copy()
    y = df.pop("SalePrice")
    # Id bilgi taşımaz. Utilities'de 1 ev hariç hepsi aynı (sıfır varyans).
    # GarageYrBlt: garajsız evlerde tanımsız ve YearBuilt ile neredeyse aynı.
    df = df.drop(columns=["Id", "Utilities", "GarageYrBlt"])

    # MSSubClass sayı gibi görünür ama konut tipini kodlayan bir kategoridir.
    df["MSSubClass"] = "MS" + df["MSSubClass"].astype(str)

    for col, mapping in ORDINAL_MAPS.items():
        # Boşluk = özellik yok → 0 (ör. havuzu olmayan evin havuz kalitesi).
        df[col] = df[col].map(mapping).fillna(0)
    for col in STRUCTURAL_NONE:
        df[col] = df[col].fillna("None")

    # Alan bilgisini tek sayıda toplayan öznitelikler.
    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["TotalBath"] = (df["FullBath"] + 0.5 * df["HalfBath"]
                       + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"])
    df["TotalPorchSF"] = df[["WoodDeckSF", "OpenPorchSF", "EnclosedPorch",
                             "3SsnPorch", "ScreenPorch"]].sum(axis=1)
    df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
    return df, y


def column_groups(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Sütunları sayısal ve kategorik olarak ayırır."""
    categorical = X.select_dtypes("object").columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    return numeric, categorical


def remove_training_outliers(X: pd.DataFrame, y: pd.Series):
    """De Cock'un (2011) işaret ettiği aykırılar: çok büyük ama çok ucuz satılmış evler.

    Yalnızca eğitim setine uygulanır; test seti olduğu gibi kalır.
    """
    mask = (X["GrLivArea"] > 4000) & (y < 300_000)
    return X[~mask], y[~mask], X.index[mask].tolist()


class SkewCorrector(TransformerMixin, BaseEstimator):
    """Çarpık sayısal sütunlara Yeo-Johnson dönüşümü.

    Hangi sütunların çarpık olduğu ve dönüşümün λ parametresi yalnızca
    eğitim verisinden öğrenilir. Box-Cox yalnızca pozitif değerlerde
    tanımlıdır; birçok alan sütunu 0 içerdiği için onun genellemesi olan
    Yeo-Johnson kullanılır. Az sayıda farklı değeri olan sayım/sıralı
    sütunlar (oda sayısı, kalite puanı) dönüştürülmez.
    """

    def __init__(self, threshold: float = 0.75, min_unique: int = 15):
        self.threshold = threshold
        self.min_unique = min_unique

    def fit(self, X, y=None):
        """Çarpıklığı eşiği aşan sütunları seçer ve Yeo-Johnson dönüşümünü yalnızca eğitimde öğrenir."""
        X = pd.DataFrame(X)
        skew = X.skew()
        self.skew_before_ = skew
        self.columns_ = [c for c in X.columns
                         if abs(skew[c]) > self.threshold and X[c].nunique() >= self.min_unique]
        self.power_ = (PowerTransformer(method="yeo-johnson", standardize=False)
                       .fit(X[self.columns_]) if self.columns_ else None)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        """Seçilen sütunlara eğitimde öğrenilen Yeo-Johnson dönüşümünü uygular."""
        X = pd.DataFrame(X, columns=self.feature_names_in_).copy()
        if self.columns_:
            X[self.columns_] = self.power_.transform(X[self.columns_])
        return X

    def get_feature_names_out(self, input_features=None):
        """Çıktı sütun adları (girdiyle aynı)."""
        return self.feature_names_in_


def vif_values(X: pd.DataFrame) -> pd.Series:
    """Her sütun için VIF_j = 1 / (1 - R²_j); R²_j, j'nin diğerlerine regresyonundan."""
    values = X.to_numpy(dtype=float)
    values = values - values.mean(axis=0)
    out = {}
    for j, col in enumerate(X.columns):
        target = values[:, j]
        others = np.delete(values, j, axis=1)
        coef, *_ = np.linalg.lstsq(others, target, rcond=None)
        resid = target - others @ coef
        ss_tot = target @ target
        r2 = 1 - (resid @ resid) / ss_tot if ss_tot > 0 else 1.0
        out[col] = np.inf if r2 >= 1 - 1e-10 else 1 / (1 - r2)
    return pd.Series(out)


class VIFSelector(TransformerMixin, BaseEstimator):
    """Çoklu doğrusal bağlantı temizliği.

    VIF'i en yüksek sütun, tüm VIF'ler eşiğin altına inene kadar teker teker
    çıkarılır. Hangi sütunların çıkarılacağı yalnızca eğitim verisinden
    belirlenir.
    """

    def __init__(self, threshold: float = 10.0):
        self.threshold = threshold

    def fit(self, X, y=None):
        """VIF eşiği aşılmayana dek en yüksek VIF'li sütunu adım adım çıkarır (yalnızca eğitimde)."""
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.vif_initial_ = vif_values(X)
        keep, self.dropped_ = list(X.columns), []
        while len(keep) > 1:
            vif = vif_values(X[keep])
            worst = vif.idxmax()
            if vif[worst] <= self.threshold:
                break
            self.dropped_.append((worst, vif[worst]))
            keep.remove(worst)
        self.keep_ = keep
        self.vif_final_ = vif_values(X[keep])
        return self

    def transform(self, X):
        """Eğitimde tutulan sütunları seçer."""
        return pd.DataFrame(X, columns=self.feature_names_in_)[self.keep_]

    def get_feature_names_out(self, input_features=None):
        """VIF elemesinden sonra kalan sütun adları."""
        return np.asarray(self.keep_, dtype=object)


def build_linear_preprocessor(numeric: list[str], categorical: list[str],
                              vif_threshold: float = 10.0) -> ColumnTransformer:
    """Ridge/Lasso ve yapay sinir ağı için: imputasyon → Yeo-Johnson → VIF → RobustScaler."""
    num = make_pipeline(SimpleImputer(strategy="median"),
                        SkewCorrector(),
                        VIFSelector(vif_threshold),
                        RobustScaler())
    # 10'dan az görülen seviyeler "infrequent" altında birleştirilir.
    cat = make_pipeline(SimpleImputer(strategy="most_frequent"),
                        OneHotEncoder(handle_unknown="infrequent_if_exist",
                                      min_frequency=10, sparse_output=False))
    ct = ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)],
                           verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")
