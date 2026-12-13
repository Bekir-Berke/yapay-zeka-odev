"""Modül 6 modelleri ve testleri.

Ekonometri (linearmodels):
- Pooled OLS: tüm gözlemler tek havuz; ülke farkları yok sayılır.
- İki yönlü Sabit Etkiler (FE): yᵢₜ = αᵢ + λₜ + xᵢₜ'β + εᵢₜ. αᵢ ve λₜ
  demeaning (within dönüşümü) ile yok edilir; αᵢ'nin x ile ilişkili olmasına izin verir.
- Rassal Etkiler (RE): αᵢ ~ iid ve x'ten bağımsız varsayılır; GLS ile
  kısmi demeaning (θ) yapar. Yıl kuklaları eklenerek FE ile eşdeğer zaman yapısı verilir.
- Hausman ve Mundlak testleri: H₀ = "αᵢ ile x ilişkisiz" (RE tutarlı ve etkin).

Tahmin (train → test):
- FE: ŷᵢₜ = ȳᵢ + (xᵢₜ − x̄ᵢ)'β   (ortalamalar train'den; gelecekteki λₜ bilinmediği
  için train ortalamasında tutulur).
- RE: ŷᵢₜ = c + xᵢₜ'β + λ̄ + ûᵢ   (ûᵢ: ülke etkisinin BLUP tahmini).
- Panel GBM: LightGBM, her değişkenin within ve between bileşenlerinden öğrenir.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from linearmodels.panel import PanelOLS, PooledOLS, RandomEffects
from scipy import stats

from src.common.config import SEED
from src.m6_panel.preprocess import (ENTITY, REGRESSORS, TARGET, TIME,
                                     entity_means, within_between)


# --------------------------------------------------------------------------- #
# Tasarım matrisleri
# --------------------------------------------------------------------------- #
def _indexed(df):
    return df.set_index([ENTITY, TIME]).sort_index()


def _year_dummies(d: pd.DataFrame) -> pd.DataFrame:
    years = d.index.get_level_values(TIME)
    return pd.get_dummies(years, prefix="yıl", drop_first=True, dtype=float).set_axis(d.index)


def _with_const(X):
    return pd.concat([pd.Series(1.0, index=X.index, name="const"), X], axis=1)


def fit_fe(df, cov="clustered"):
    """İki yönlü FE: ülke etkileri within dönüşümüyle, yıl etkileri kukla
    değişkenlerle (LSDV). İkisi matematiksel olarak eşdeğerdir; bu biçimde
    yıl etkileri λₜ doğrudan katsayı olarak okunur."""
    d = _indexed(df)
    X = pd.concat([d[REGRESSORS], _year_dummies(d)], axis=1)
    kw = {"cov_type": "clustered", "cluster_entity": True} if cov == "clustered" else {}
    return PanelOLS(d[TARGET], X, entity_effects=True).fit(**kw)


def fit_re(df, cov="clustered", extra=None):
    """Yıl kuklalı Rassal Etkiler (GLS) modeli; varsayılan olarak ülkeye göre kümelenmiş SE."""
    d = _indexed(df)
    X = pd.concat([d[REGRESSORS]] + ([extra.loc[d.index]] if extra is not None else [])
                  + [_year_dummies(d)], axis=1)
    kw = {"cov_type": "clustered", "cluster_entity": True} if cov == "clustered" else {}
    return RandomEffects(d[TARGET], _with_const(X)).fit(**kw)


def fit_pooled(df):
    """Yıl kuklalı, ülkeye göre kümelenmiş SE'li havuzlanmış OLS."""
    d = _indexed(df)
    X = _with_const(pd.concat([d[REGRESSORS], _year_dummies(d)], axis=1))
    return PooledOLS(d[TARGET], X).fit(cov_type="clustered", cluster_entity=True)


# --------------------------------------------------------------------------- #
# Testler ve bilgi kriterleri
# --------------------------------------------------------------------------- #
def hausman(df) -> dict:
    """H = (b_FE − b_RE)' [V_FE − V_RE]⁻¹ (b_FE − b_RE) ~ χ²(k).

    Klasik (robust olmayan) kovaryanslar kullanılır: test, H₀ altında RE'nin
    etkin olduğu varsayımına dayanır. Fark matrisi pozitif tanımlı değilse
    genelleştirilmiş ters (pinv) kullanılır ve serbestlik derecesi rank'a eşitlenir.
    """
    fe, re = fit_fe(df, cov="unadjusted"), fit_re(df, cov="unadjusted")
    b = fe.params[REGRESSORS] - re.params[REGRESSORS]
    V = fe.cov.loc[REGRESSORS, REGRESSORS] - re.cov.loc[REGRESSORS, REGRESSORS]
    eig = np.linalg.eigvalsh(V)
    stat = float(b @ np.linalg.pinv(V) @ b)
    dof = int(np.linalg.matrix_rank(V))
    return {"istatistik": stat, "sd": dof, "p": stats.chi2.sf(stat, dof),
            "fark matrisi pozitif tanımlı": bool(eig.min() > 0)}


def mundlak(df) -> dict:
    """Mundlak (1978) / korelasyonlu rassal etkiler testi, kümeye dayanıklı.

    RE modeline x'lerin ülke ortalamaları eklenir; ortalamaların katsayıları
    birlikte sıfırsa αᵢ ile x ilişkisizdir (RE geçerli). Hausman'ın aksine
    heteroskedastisite ve otokorelasyona dayanıklıdır.
    """
    d = _indexed(df)
    means = d.groupby(level=ENTITY)[REGRESSORS].transform("mean").add_suffix("_ort")
    res = fit_re(df, cov="clustered", extra=means)
    names = means.columns
    b = res.params[names]
    V = res.cov.loc[names, names]
    stat = float(b @ np.linalg.pinv(V) @ b)
    return {"istatistik": stat, "sd": len(names), "p": stats.chi2.sf(stat, len(names))}


def panel_r2(y: pd.Series, fitted: pd.Series) -> dict:
    """Stata tanımlı panel R²'leri (kare korelasyon), MultiIndex (ülke, yıl) üzerinde.

    fitted = modelin sistematik kısmı x'β (yıl etkileri dahil, ülke etkisi hariç).
    within : corr²(yᵢₜ − ȳᵢ, ŷᵢₜ − ŷ̄ᵢ)   ülke içi değişimi açıklama gücü
    between: corr²(ȳᵢ, ŷ̄ᵢ)              ülkeler arası farkları açıklama gücü
    overall: corr²(yᵢₜ, ŷᵢₜ)
    """
    g = y.index.get_level_values(ENTITY)
    yw, fw = y - y.groupby(g).transform("mean"), fitted - fitted.groupby(g).transform("mean")
    corr2 = lambda a, b: float(np.corrcoef(a, b)[0, 1] ** 2)
    return {"Within R²": corr2(yw, fw),
            "Between R²": corr2(y.groupby(g).mean(), fitted.groupby(g).mean()),
            "Overall R²": corr2(y, fitted)}


def systematic_fit(res) -> pd.Series:
    """x'β (sabit ve yıl kuklaları dahil; ülke etkisi hariç)."""
    return res.model.exog.dataframe @ res.params


def information_criteria(y, fitted, k) -> dict:
    """Gauss olabilirliğine dayalı AIC/BIC: LL = −n/2 · [ln(2π·RSS/n) + 1]."""
    n = len(y)
    rss = float(((y - fitted) ** 2).sum())
    ll = -n / 2 * (np.log(2 * np.pi * rss / n) + 1)
    return {"LogLik": ll, "AIC": -2 * ll + 2 * k, "BIC": -2 * ll + k * np.log(n)}


# --------------------------------------------------------------------------- #
# Tahmin edici sınıflar (train'de fit, herhangi bir yılda predict)
# --------------------------------------------------------------------------- #
class PooledPredictor:
    """Tahmin deneyi için Pooled OLS; yıl etkilerinin ortalaması sabite eklenir."""
    name = "Pooled OLS"

    def fit(self, train):
        """Pooled OLS'u eğitim yıllarında uydurur."""
        res = fit_pooled(train)
        years = [c for c in res.params.index if c.startswith("yıl_")]
        self.beta = res.params[REGRESSORS]
        self.const = res.params["const"] + np.mean(np.r_[0.0, res.params[years]])
        return self

    def predict(self, df):
        """Ülke etkisi olmadan ortak katsayılarla tahmin."""
        return (self.const + df[REGRESSORS] @ self.beta).to_numpy()


class FEPredictor:
    """Tahmin deneyi için FE: eğitim ülke ortalaması + within katsayılarıyla sapma."""
    name = "Sabit Etkiler (FE)"

    def fit(self, train):
        """Within katsayılarını ve ülke ortalamalarını yalnızca eğitim yıllarından öğrenir."""
        self.beta = fit_fe(train).params[REGRESSORS]
        self.means = entity_means(train, REGRESSORS + [TARGET])
        return self

    def within(self, df):
        """Train ülke ortalamalarına göre demeaning: x̃ᵢₜ = xᵢₜ − x̄ᵢ."""
        m = self.means.loc[df[ENTITY], REGRESSORS].set_axis(df.index)
        return df[REGRESSORS] - m

    def predict(self, df):
        """ŷᵢₜ = ȳᵢ + (xᵢₜ − x̄ᵢ)·β̂ (ortalamalar eğitim döneminden)."""
        ybar = self.means.loc[df[ENTITY], TARGET].to_numpy()
        return ybar + (self.within(df) @ self.beta).to_numpy()


class REPredictor:
    """Tahmin deneyi için RE: ortak katsayılar + tahmin edilen ülke etkisi uᵢ."""
    name = "Rassal Etkiler (RE)"

    def fit(self, train):
        """RE modelini eğitim yıllarında uydurur ve ülke etkilerini saklar."""
        res = fit_re(train)
        years = [c for c in res.params.index if c.startswith("yıl_")]
        self.beta = res.params[REGRESSORS]
        self.const = res.params["const"] + np.mean(np.r_[0.0, res.params[years]])
        effects = res.estimated_effects.iloc[:, 0]
        self.u = effects.groupby(level=ENTITY).mean()
        return self

    def predict(self, df):
        """Ortak doğrusal kısım ile ülke etkisinin toplamı."""
        u = self.u.loc[df[ENTITY]].to_numpy()
        return (self.const + df[REGRESSORS] @ self.beta).to_numpy() + u


class PanelGBM:
    """Within/between ayrıştırılmış özniteliklerle LightGBM (panel yapısını koruyan GBM)."""
    name = "Panel GBM"

    def __init__(self, **params):
        self.params = params

    def features(self, df):
        """Within ve between öznitelikleri ile ülke ortalaması büyümeyi üretir."""
        X = within_between(df, self.means, REGRESSORS)
        X["ülke ort. büyüme (between)"] = self.means.loc[df[ENTITY], TARGET].to_numpy()
        return X

    def fit(self, train):
        """Ülke ortalamalarını eğitimden öğrenip LightGBM'i sabit tohumla eğitir."""
        self.means = entity_means(train, REGRESSORS + [TARGET])
        self.model = LGBMRegressor(random_state=SEED, verbose=-1, n_jobs=1, **self.params)
        self.model.fit(self.features(train), train[TARGET])
        return self

    def predict(self, df):
        """Eğitimde öğrenilen ortalamalarla öznitelik üretip tahmin eder."""
        return self.model.predict(self.features(df))


# --------------------------------------------------------------------------- #
# Zamana saygılı çapraz doğrulama (genişleyen pencere)
# --------------------------------------------------------------------------- #
CV_BLOCKS = [(2010, 2012), (2013, 2015), (2016, 2018)]


def expanding_cv_rmse(make_model, train) -> np.ndarray:
    """Her blokta yalnızca o bloktan önceki yıllarla fit, blok yıllarında RMSE.
    Ülke ortalamaları da her katta yeniden, yalnızca kat-train'den hesaplanır."""
    scores = []
    for start, end in CV_BLOCKS:
        fold_train = train[train[TIME] < start]
        fold_val = train[(train[TIME] >= start) & (train[TIME] <= end)]
        # Kat-train'de hiç görülmemiş ülkenin etkisi tahmin edilemez (ör. JPN 2013 öncesi yok).
        fold_val = fold_val[fold_val[ENTITY].isin(fold_train[ENTITY].unique())]
        pred = make_model().fit(fold_train).predict(fold_val)
        scores.append(np.sqrt(np.mean((fold_val[TARGET].to_numpy() - pred) ** 2)))
    return np.array(scores)


GBM_SPACE = {
    "n_estimators": [100, 200, 400, 600],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "num_leaves": [4, 8, 16, 31],
    "min_child_samples": [5, 10, 20, 40],
    "subsample": [0.7, 0.85, 1.0],
    "subsample_freq": [1],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0, 20.0],
}


def tune_gbm(train, n_iter=30):
    """Rastgele aramayla GBM hiperparametrelerini seçer.

    Her aday genişleyen pencereli zaman CV'siyle (geçmiş yıllar → sonraki yıl bloğu)
    puanlanır; en düşük ortalama RMSE'li aday ve kat skorları döndürülür.
    """
    rng = np.random.default_rng(SEED)
    candidates = [{k: v[rng.integers(len(v))] for k, v in GBM_SPACE.items()}
                  for _ in range(n_iter)]
    scores = Parallel(n_jobs=-1)(
        delayed(expanding_cv_rmse)(lambda p=p: PanelGBM(**p), train) for p in candidates)
    best = int(np.argmin([s.mean() for s in scores]))
    return candidates[best], scores[best]
