"""Modül 4 modelleri: Ridge, Lasso, CatBoost ve yapay sinir ağı (MLP).

Hedef dönüşümü bütün modellerde aynıdır: log(1 + fiyat), ardından
standartlaştırma. `TransformedTargetRegressor` bu dönüşümü eğitimde uygular,
tahminde tersine çevirir. Böylece modeller log ölçekte öğrenir, metrikler
dolar cinsinden hesaplanır.
"""
import numpy as np
from catboost import CatBoostRegressor
from scipy.stats import loguniform, randint
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.common.config import SEED
from src.m4_regression.preprocess import build_linear_preprocessor


def _wrap(model) -> TransformedTargetRegressor:
    target = make_pipeline(FunctionTransformer(np.log1p, np.expm1, check_inverse=False),
                           StandardScaler())
    return TransformedTargetRegressor(regressor=model, transformer=target)


def linear_style(model):
    """Ön işleme (imputasyon, Yeo-Johnson, VIF, RobustScaler, one-hot) + model."""
    def build(numeric, categorical):
        """Doğrusal ön işleme ile sarılmış modeli tek hatta birleştirir."""
        return Pipeline([("prep", build_linear_preprocessor(numeric, categorical)),
                         ("model", _wrap(model))])
    return build


class CatBoostSK(RegressorMixin, BaseEstimator):
    """CatBoostRegressor için sklearn uyumlu ince sarmalayıcı.

    CatBoost `cat_features` parametresini kurucuda değiştirdiği için
    sklearn'ün `clone` işlemi (RandomizedSearchCV bunu kullanır) hata verir.
    Bu sınıf parametreleri olduğu gibi saklar, modeli `fit` anında kurar.
    """

    def __init__(self, cat_features=(), iterations=1000, learning_rate=0.05,
                 depth=6, l2_leaf_reg=3.0):
        self.cat_features = cat_features
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg

    def prepare(self, X):
        """Kategorik boşlukları sabit bir kategoriyle doldurur (CatBoost NaN
        kategorisi kabul etmez). Sabit değer olduğu için veriden öğrenilmez."""
        X = X.copy()
        cats = list(self.cat_features)
        X[cats] = X[cats].fillna("Missing")
        return X

    def fit(self, X, y):
        """Kategorik sütunları doğal olarak işleyen CatBoost modelini sabit tohumla eğitir."""
        self.model_ = CatBoostRegressor(
            cat_features=list(self.cat_features), iterations=self.iterations,
            learning_rate=self.learning_rate, depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg, loss_function="RMSE", random_seed=SEED,
            thread_count=1, verbose=0, allow_writing_files=False)
        self.model_.fit(self.prepare(X), y)
        return self

    def predict(self, X):
        """Eğitimdeki ön hazırlığı uygulayıp tahmin döndürür."""
        return self.model_.predict(self.prepare(X))


def catboost_style(numeric, categorical):
    """CatBoost kategorikleri kendisi kodlar (ordered target statistics) ve
    eksik sayısal değerleri kendisi işler; ağaç tabanlı olduğu için ölçekleme,
    çarpıklık dönüşümü ve VIF seçimi gerekmez."""
    return Pipeline([("model", _wrap(CatBoostSK(cat_features=tuple(categorical))))])


P = "model__regressor__"
# Ad → (pipeline kurucusu, arama uzayı, deneme sayısı)
MODELS = {
    "Ridge": (
        linear_style(Ridge(random_state=SEED)),
        {P + "alpha": loguniform(1e-2, 1e3)},
        20,
    ),
    "Lasso": (
        linear_style(Lasso(max_iter=50_000, random_state=SEED)),
        {P + "alpha": loguniform(1e-4, 1e-1)},
        20,
    ),
    "CatBoost": (
        catboost_style,
        {
            P + "iterations": randint(600, 1800),
            P + "learning_rate": loguniform(0.02, 0.1),
            P + "depth": randint(4, 8),
            P + "l2_leaf_reg": loguniform(1, 20),
        },
        15,
    ),
    "Yapay Sinir Ağı": (
        linear_style(MLPRegressor(max_iter=3000, early_stopping=True,
                                  n_iter_no_change=30, random_state=SEED)),
        {
            P + "hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
            P + "alpha": loguniform(1e-3, 30),
            P + "learning_rate_init": loguniform(1e-4, 3e-3),
        },
        15,
    ),
}
