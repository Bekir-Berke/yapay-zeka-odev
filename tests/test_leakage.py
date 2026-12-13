"""Veri sızıntısı testleri.

Her testin fikri aynı: test (gelecek) tarafındaki veriyi bozarız; eğitim tarafında
öğrenilen hiçbir şey değişmemelidir. Değişiyorsa bilgi test tarafından sızıyordur.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from conftest import require
from src.common.config import SEED


# --- M1: hasta-arası protokol -------------------------------------------------

def test_m1_ds1_ds2_patients_disjoint():
    from src.m1_signal.preprocess import DS1, DS2

    assert not set(DS1) & set(DS2)


def test_m1_validation_split_by_patient():
    from src.m1_signal.models import patient_validation_split

    records = np.repeat([f"r{i}" for i in range(20)], 100)
    y = np.tile(np.arange(4), len(records) // 4)
    train_mask, val_mask, val_recs = patient_validation_split(records, y)
    assert not set(records[train_mask]) & set(records[val_mask])
    assert set(records[val_mask]) == set(val_recs)


# --- M2: normalizasyon yalnızca eğitimden --------------------------------------

def test_m2_channel_stats_use_only_given_images():
    from src.m2_image.preprocess import channel_stats

    gen = torch.Generator().manual_seed(SEED)
    train = torch.randint(0, 128, (50, 3, 8, 8), dtype=torch.uint8, generator=gen)
    test = torch.full((50, 3, 8, 8), 255, dtype=torch.uint8)
    mean_train, _ = channel_stats(train)
    mean_both, _ = channel_stats(torch.cat([train, test]))
    assert all(m < 0.5 for m in mean_train)
    assert mean_train != mean_both


# --- M3: SMOTE ve ön işleme yalnızca fit sırasında -----------------------------

def test_m3_smote_not_applied_at_predict_and_prep_fit_on_train():
    require("m3_classification/bank_marketing.csv")
    from sklearn.linear_model import LogisticRegression

    from src.m3_classification import data
    from src.m3_classification.models import make_pipeline
    from src.m3_classification.preprocess import clean

    X, y = clean(data.load())
    idx = X.sample(3000, random_state=SEED).index
    X_tr, X_te, y_tr = X.loc[idx[:2000]], X.loc[idx[2000:]], y.loc[idx[:2000]]

    pipe = make_pipeline(LogisticRegression(max_iter=500), smote=True).fit(X_tr, y_tr)
    # predict sentetik örnek üretmez: çıktı sayısı girdi sayısına eşittir.
    assert len(pipe.predict_proba(X_te)) == len(X_te)

    # Test satırlarını bozmak, eğitimde öğrenilen dönüşümü değiştirmemelidir.
    before = pipe.named_steps["prep"].transform(X_tr)
    X_te_bad = X_te.copy()
    X_te_bad["age"] = 10_000
    pipe.predict_proba(X_te_bad)
    after = pipe.named_steps["prep"].transform(X_tr)
    assert np.array_equal(before, after)


# --- M5: TimeSeriesSplit ve pencere geleceğe bakmaz ----------------------------

def _synthetic_daily(n=900):
    idx = pd.date_range("2015-01-01", periods=n, freq="D")
    rng = np.random.default_rng(SEED)
    return pd.DataFrame({"load": 50 + rng.normal(size=n)}, index=idx)


def test_m5_cross_validation_trains_only_on_past():
    from src.m5_timeseries.run import cross_validate

    seen = []

    class Spy:
        def fit(self, train):
            self.last = train.index.max()
            return self

        def predict(self, history, targets):
            seen.append((self.last, targets.min(), history.index.max(), targets.max()))
            return np.zeros(len(targets))

    cross_validate({"spy": Spy}, _synthetic_daily(), mase_scale=1.0)
    assert len(seen) == 4
    for last_train, first_target, last_history, last_target in seen:
        assert last_train < first_target
        assert last_history == last_target   # tahmin anında hedeften sonrası görünmez


def test_m5_windows_ignore_future_values():
    from src.m5_timeseries.preprocess import make_windows

    require("m5_timeseries/de_load_hourly.csv", "m5_timeseries/de_temperature_daily.csv")
    from src.m5_timeseries.preprocess import build_daily

    df = build_daily().iloc[:200]
    targets = df.index[100:101]
    seq_a, _, _ = make_windows(df, targets, window=28)
    future_bad = df.copy()
    future_bad.loc[future_bad.index >= targets[0], "load"] = 1e6
    seq_b, _, _ = make_windows(future_bad, targets, window=28)
    assert np.array_equal(seq_a, seq_b)


def test_m5_scaler_learns_only_from_train():
    from src.m5_timeseries.preprocess import SCALED, Scaler

    require("m5_timeseries/de_load_hourly.csv", "m5_timeseries/de_temperature_daily.csv")
    from src.m5_timeseries.preprocess import build_daily, split

    train, test, stress = split(build_daily())
    assert train.index.max() < test.index.min() <= test.index.max() < stress.index.min()
    scaler = Scaler().fit(train)
    pd.testing.assert_series_equal(scaler.mean_, train[SCALED].mean())


# --- M6: zamana göre bölme, öğrenilen adımlar yalnızca train'den ----------------

def test_m6_split_ignores_test_period():
    require("m6_panel/wdi_oecd_panel.csv")
    from src.m6_panel import data
    from src.m6_panel.preprocess import REGRESSORS, TEST_START, TIME, prepare_split

    panel = data.load()
    train_a, test_a = prepare_split(panel)
    assert train_a[TIME].max() < TEST_START <= test_a[TIME].min()

    bad = panel.copy()
    future = bad[TIME] >= TEST_START
    numeric = bad.select_dtypes("number").columns.drop(TIME)
    bad.loc[future, numeric] = bad.loc[future, numeric] * 100 + 1e6
    train_b, _ = prepare_split(bad)
    pd.testing.assert_frame_equal(train_a[REGRESSORS], train_b[REGRESSORS])


def test_m6_expanding_cv_uses_only_earlier_years():
    require("m6_panel/wdi_oecd_panel.csv")
    from src.m6_panel import data
    from src.m6_panel.models import CV_BLOCKS, expanding_cv_rmse
    from src.m6_panel.preprocess import TIME, prepare_split

    train, _ = prepare_split(data.load())
    seen = []

    class Spy:
        def fit(self, fold_train):
            self.max_year = fold_train[TIME].max()
            return self

        def predict(self, fold_val):
            seen.append((self.max_year, fold_val[TIME].min()))
            return np.zeros(len(fold_val))

    expanding_cv_rmse(Spy, train)
    assert len(seen) == len(CV_BLOCKS)
    assert all(max_train < first_val for max_train, first_val in seen)


@pytest.mark.parametrize("model_name", ["FEPredictor", "PanelGBM"])
def test_m6_entity_means_come_from_train(model_name):
    require("m6_panel/wdi_oecd_panel.csv")
    from src.m6_panel import data, models
    from src.m6_panel.preprocess import REGRESSORS, TARGET, entity_means, prepare_split

    train, _ = prepare_split(data.load())
    model = getattr(models, model_name)().fit(train)
    pd.testing.assert_frame_equal(model.means, entity_means(train, REGRESSORS + [TARGET]))
