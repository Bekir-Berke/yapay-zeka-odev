"""Modül 3 modelleri: Lojistik Regresyon, LightGBM, MLP.

Her model aynı pipeline içinde çalışır:
    ön işleme → SMOTE → sınıflandırıcı
imblearn Pipeline'ı SMOTE'u yalnızca `fit` sırasında çalıştırır; `predict`
aşamasında atlar. Böylece sentetik örnekler yalnızca eğitim katlarında
üretilir, doğrulama/test verisi hiç değişmez.
"""
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from src.common.config import SEED
from src.m3_classification.preprocess import build_preprocessor


# SMOTE'un kendi hiperparametreleri de çapraz doğrulamayla seçilir.
# sampling_strategy = çoğaltma sonrası azınlık/çoğunluk oranı (orijinali ≈ 0,13).
# 1,0 tam eşitleme demektir; daha düşük oranlar daha az sentetik örnek üretir.
SMOTE_SPACE = {
    "smote__sampling_strategy": [0.25, 0.5, 0.75, 1.0],
    "smote__k_neighbors": [3, 5, 10],
}


def make_pipeline(model, smote: bool = True) -> Pipeline:
    """Ön işleme → (isteğe bağlı) SMOTE → model hattı.

    imblearn Pipeline'ı SMOTE'u yalnızca fit sırasında, yani CV'nin
    eğitim katlarında uygular; doğrulama ve test verisi sentetik örnek görmez.
    """
    return Pipeline([
        ("prep", build_preprocessor()),
        ("smote", SMOTE(random_state=SEED) if smote else "passthrough"),
        ("model", model),
    ])


# Ad → (sınıflandırıcı, RandomizedSearchCV arama uzayı, deneme sayısı)
MODELS = {
    "Lojistik Regresyon": (
        LogisticRegression(max_iter=2000, random_state=SEED),
        {"model__C": loguniform(1e-3, 1e2)},
        10,
    ),
    "LightGBM": (
        LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=1),
        {
            "model__n_estimators": randint(100, 600),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__num_leaves": randint(8, 64),
            "model__min_child_samples": randint(10, 100),
            "model__subsample": uniform(0.6, 0.4),
            "model__subsample_freq": [1],
            "model__colsample_bytree": uniform(0.6, 0.4),
            "model__reg_lambda": loguniform(1e-3, 10),
        },
        20,
    ),
    "MLP": (
        MLPClassifier(max_iter=300, early_stopping=True, n_iter_no_change=10,
                      random_state=SEED),
        {
            "model__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
            "model__alpha": loguniform(1e-5, 1e-1),
            "model__learning_rate_init": loguniform(3e-4, 3e-3),
        },
        10,
    ),
}
