"""Modül 5 – Zaman serisi (Almanya günlük elektrik yükü) uçtan uca çalıştırma.

    python -m src.m5_timeseries.run

Akış:
1. Günlük seri; ADF/KPSS durağanlık testleri; MSTL ayrıştırma.
2. Gecikme korelasyonu: ACF, PACF ve sıcaklık→yük çapraz korelasyonu.
3. SARIMA derecesi AIC ile (yalnızca eğitim dönemi).
4. TimeSeriesSplit (4 kat × 91 gün) ile sızıntısız çapraz doğrulama.
5. 2015–2018 ile fit → 2019 testinde 1 adım ileri tahmin; 2020 stres testi (COVID).
6. Hata analizi ve en iyi derin öğrenme modelinde SHAP ile gecikme önemi.
"""
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.stattools import acf, ccf, pacf

from src.common.config import SEED, TABLES, set_seed
from src.common.explain import plot_shap_summary
from src.common.metrics import time_series_metrics
from src.common.plotting import GRID, NEUTRAL, SERIES, TEXT, TEXT_2, savefig
from src.m5_timeseries.models import (PROPHET_REGRESSORS, ProphetModel,
                                      RNNForecaster, SarimaxModel,
                                      SeasonalNaive, select_sarima_order)
from src.m5_timeseries.preprocess import (EXOG, NEXT_FEATURES, SEQ_FEATURES,
                                          STRESS_END, STRESS_START, TEST_END,
                                          TEST_START, TRAIN_END, build_daily,
                                          decompose, split,
                                          stationarity_table)

MODULE = "m5_timeseries"
OUT = TABLES / MODULE
COLORS = {"SARIMAX": SERIES[0], "Prophet": SERIES[1], "LSTM": SERIES[2], "GRU": SERIES[3],
          "Mevsimsel naif (t−7)": NEUTRAL}


def save_table(df: pd.DataFrame, name: str, floatfmt: str = ".4f") -> None:
    """Tabloyu hem CSV hem Markdown olarak modülün tablo klasörüne yazar."""
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv")
    (OUT / f"{name}.md").write_text(df.to_markdown(floatfmt=floatfmt))


# --------------------------------------------------------------------------- #
# Keşif ve tanı
# --------------------------------------------------------------------------- #
def plot_series(df) -> None:
    """Günlük yük serisini test ve stres dönemlerini işaretleyerek çizer."""
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(df.index, df["load"], color=SERIES[0], linewidth=0.8)
    top = df["load"].max() + 4
    for (start, end, label), alpha in zip([(TEST_START, TEST_END, "Test 2019"),
                                           (STRESS_START, STRESS_END, "Stres testi 2020")],
                                          (0.5, 1.0)):
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        ax.axvspan(a, b, color=GRID, alpha=alpha, linewidth=0)
        ax.text(a + (b - a) / 2, top - 0.5, label, fontsize=9, color=TEXT_2,
                ha="center", va="top")
    ax.axvline(pd.Timestamp(STRESS_START), color=NEUTRAL, linewidth=0.8)
    ax.set_ylim(top=top)
    ax.set(title="Almanya günlük ortalama elektrik yükü", ylabel="GW")
    savefig(fig, MODULE, "series")


def plot_decomposition(res) -> None:
    """MSTL ayrıştırmasının trend, haftalık/yıllık mevsimsellik ve kalıntı bileşenlerini çizer."""
    parts = [("Gözlenen", res.observed), ("Trend", res.trend),
             ("Haftalık mevsimsellik", res.seasonal["seasonal_7"]),
             ("Yıllık mevsimsellik", res.seasonal["seasonal_365"]), ("Kalıntı", res.resid)]
    fig, axes = plt.subplots(len(parts), 1, figsize=(11, 8), sharex=True)
    for ax, (label, s) in zip(axes, parts):
        ax.plot(s.index, s, color=SERIES[0], linewidth=0.7)
        ax.text(0.005, 0.97, label, transform=ax.transAxes, fontsize=9, color=TEXT,
                va="top", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    axes[0].set_title("MSTL ayrıştırması (eğitim dönemi 2015–2018, GW)")
    savefig(fig, MODULE, "mstl_decomposition")


def lag_correlations(train) -> pd.DataFrame:
    """ACF/PACF (yük) ve sıcaklık → yük çapraz korelasyonu.

    Çapraz korelasyon, ikisinin ortak yıllık mevsimselliği sahte korelasyon
    yaratmasın diye haftalık farkı alınmış seriler üzerinde hesaplanır.
    """
    nlags = 35
    y = train["load"]
    a, p = acf(y, nlags=nlags), pacf(y, nlags=nlags)
    dy, dt = y.diff(7).dropna(), train["temp"].diff(7).dropna()
    # ccf(x, y)[k] = corr(xₜ₊ₖ, yₜ); burada x = yük, y = sıcaklık → k günlük gecikmeli sıcaklık
    c = ccf(dy, dt, adjusted=False)[:15]
    bound = 1.96 / np.sqrt(len(y))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, vals, title, start in [(axes[0], a, "ACF – yük", 1), (axes[1], p, "PACF – yük", 1),
                                   (axes[2], c, "Çapraz korelasyon: sıcaklık(t−k) → yük(t)\n(Δ7 farkı alınmış)", 0)]:
        k = np.arange(start, len(vals))
        ax.vlines(k, 0, vals[start:], color=SERIES[0], linewidth=2)
        ax.plot(k, vals[start:], "o", color=SERIES[0], markersize=4)
        ax.axhspan(-bound, bound, color=GRID, alpha=0.8, linewidth=0)
        ax.axhline(0, color=TEXT_2, linewidth=0.8)
        ax.set(title=title, xlabel="Gecikme k (gün)")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    for k in (7, 14, 21, 28):
        axes[0].annotate(str(k), (k, a[k]), textcoords="offset points", xytext=(0, 6),
                         ha="center", fontsize=8, color=TEXT)
    savefig(fig, MODULE, "lag_correlations")

    table = pd.DataFrame({"ACF": a[1:22], "PACF": p[1:22]}, index=range(1, 22))
    table["Sıcaklık CCF (Δ7)"] = pd.Series(c, index=range(0, len(c)))
    table.index.name = "Gecikme (gün)"
    return table


# --------------------------------------------------------------------------- #
# Değerlendirme
# --------------------------------------------------------------------------- #
def evaluate(models: dict, history, targets, mase_scale) -> tuple[pd.DataFrame, dict]:
    """Her modelin hedef günlerdeki tahminlerini ve zaman serisi metriklerini hesaplar."""
    y = history["load"].loc[targets]
    y_prev = history["load"].shift(1).loc[targets]
    rows, preds = {}, {}
    for name, model in models.items():
        preds[name] = model.predict(history, targets)
        rows[name] = time_series_metrics(y, preds[name], y_prev, mase_scale)
    return pd.DataFrame(rows).T, preds


def cross_validate(factories: dict, train, mase_scale) -> pd.DataFrame:
    """TimeSeriesSplit: her katta yalnızca geçmişle fit, sonraki 91 günde 1 adım ileri.
    Ölçekleme/pencere/parametreler her katın eğitim kısmından yeniden öğrenilir."""
    tscv = TimeSeriesSplit(n_splits=4, test_size=91)
    scores = {name: {"RMSE": [], "MASE": []} for name in factories}
    for fold, (tr_idx, va_idx) in enumerate(tscv.split(train)):
        fold_train = train.iloc[tr_idx]
        targets = train.index[va_idx]
        history = train.iloc[: va_idx[-1] + 1]
        for name, make in factories.items():
            m = make().fit(fold_train)
            pred = m.predict(history, targets)
            r = time_series_metrics(history["load"].loc[targets], pred,
                                    history["load"].shift(1).loc[targets], mase_scale)
            scores[name]["RMSE"].append(r["RMSE"])
            scores[name]["MASE"].append(r["MASE"])
        print(f"    kat {fold + 1}/4 tamam ({targets[0].date()} – {targets[-1].date()})", flush=True)
    return pd.DataFrame({name: {f"CV {k}": f"{np.mean(v):.3f} ± {np.std(v):.3f}"
                                for k, v in s.items()} for name, s in scores.items()}).T


def plot_forecasts(history, preds, targets, name, title, zoom) -> None:
    """En iyi RNN tahminini tüm dönem için, tüm modelleri yakın planda çizer."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7))
    y = history["load"].loc[targets]
    best = min((n for n in preds if n in ("LSTM", "GRU")),
               key=lambda n: np.mean(np.abs(y - preds[n])))
    ax1.plot(targets, y, color=TEXT, linewidth=1.2, label="Gerçek")
    ax1.plot(targets, preds[best], color=COLORS[best], linewidth=1.2, label=best)
    ax1.set(title=f"{title} – gerçek ve {best}", ylabel="GW")
    ax1.legend(loc="lower left", ncol=2)
    z = targets[(targets >= zoom[0]) & (targets <= zoom[1])]
    ax2.plot(z, y.loc[z], color=TEXT, linewidth=2, label="Gerçek")
    for n, p in preds.items():
        s = pd.Series(p, index=targets).loc[z]
        ax2.plot(z, s, color=COLORS[n], linewidth=1.5,
                 linestyle="--" if n.startswith("Mevsimsel") else "-", label=n)
    hol = history.loc[z][history.loc[z, "holiday"] == 1].index
    for d in hol:
        ax2.axvline(d, color=GRID, linewidth=6, zorder=0)
    ax2.set(title=f"Yakın plan: {zoom[0]} – {zoom[1]} (gri dikey bant = resmî tatil)", ylabel="GW")
    ax2.legend(loc="lower left", ncol=3, fontsize=8)
    savefig(fig, MODULE, name)


def error_breakdown(history, preds, targets) -> pd.DataFrame:
    """Hata analizi: iş günü, hafta sonu, resmî tatil ve Noel dönemi için model başına MAE."""
    y = history["load"].loc[targets]
    h = history.loc[targets]
    groups = {"Normal iş günü": (h["holiday"] == 0) & (h["xmas"] == 0) & (h["dow"] < 5),
              "Hafta sonu": (h["holiday"] == 0) & (h["xmas"] == 0) & (h["dow"] >= 5),
              "Resmî tatil": h["holiday"] == 1,
              "Noel–Yılbaşı (24.12–1.1)": h["xmas"] == 1}
    return pd.DataFrame({g: {n: float(np.mean(np.abs(y[m] - pd.Series(p, index=targets)[m])))
                             for n, p in preds.items()} | {"gün sayısı": int(m.sum())}
                         for g, m in groups.items()}).T


# --------------------------------------------------------------------------- #
# SHAP: gecikme önemi
# --------------------------------------------------------------------------- #
def shap_lags(model: RNNForecaster, history, train, targets) -> pd.DataFrame:
    """GradientExplainer (beklenen gradyanlar) ile her girdi hücresinin katkısı.
    Değerler ölçekli çıktıdan GW'a çevrilir (yük standart sapmasıyla çarpılır)."""
    torch.manual_seed(SEED)
    bg_idx = train.index[model.window:]
    bg_idx = bg_idx[np.random.default_rng(SEED).choice(len(bg_idx), 200, replace=False)]
    background = model.inputs(train, pd.DatetimeIndex(sorted(bg_idx)))
    X_seq, X_next = model.inputs(history, targets)
    explainer = shap.GradientExplainer(model.net, list(background))
    sv_seq, sv_next = explainer.shap_values([X_seq, X_next], nsamples=200)
    gw = float(model.scaler.std_["load"])
    sv_seq, sv_next = sv_seq[..., 0] * gw, sv_next[..., 0] * gw   # (n, W, F), (n, F_next)
    W = model.window

    # 1) Gecikme (lag) önemi: pencerede k gün önceki hücrelerin ortalama |SHAP|'i
    lag_imp = pd.DataFrame(np.abs(sv_seq).mean(axis=0)[::-1], columns=SEQ_FEATURES,
                           index=pd.Index(range(1, W + 1), name="Gecikme (gün)"))
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.bar(lag_imp.index, lag_imp["load"], color=SERIES[2], width=0.75)
    ax.bar(lag_imp.index, lag_imp["temp"], bottom=lag_imp["load"], color=SERIES[0], width=0.75)
    ax.set(xlabel="Gecikme k (hedef günden k gün önce)", ylabel="Ort. |SHAP| (GW)",
           title=f"{model.name}: hangi gecikmeler tahmine katkı veriyor? (test 2019)")
    ax.set_xticks(range(1, W + 1, 1 if W <= 14 else 3))
    ax.legend(["yük(t−k)", "sıcaklık(t−k)"], loc="upper right")
    ax.grid(axis="x", visible=False)
    savefig(fig, MODULE, "shap_lag_importance")

    # 2) Seçilmiş öznitelikler için özet (beeswarm)
    raw_seq = X_seq.numpy()
    cols, vals, shaps = [], [], []
    for k in (1, 2, 3, 6, 7, 14, 21, 28):
        cols.append(f"yük(t−{k})")
        vals.append(raw_seq[:, W - k, 0])
        shaps.append(sv_seq[:, W - k, 0])
    for j, f in enumerate(NEXT_FEATURES):
        cols.append(f"{f}(t)")
        vals.append(X_next.numpy()[:, j])
        shaps.append(sv_next[:, j])
    plot_shap_summary(np.column_stack(shaps), pd.DataFrame(np.column_stack(vals), columns=cols),
                      MODULE, "shap_summary",
                      f"SHAP özet grafiği – {model.name} (test 2019, GW)", max_display=13)

    totals = pd.Series({f"{f} (pencere toplamı)": np.abs(sv_seq[:, :, i]).sum(axis=1).mean()
                        for i, f in enumerate(SEQ_FEATURES)}
                       | {f"{f}(t)": np.abs(sv_next[:, j]).mean()
                          for j, f in enumerate(NEXT_FEATURES)}, name="Ort. |SHAP| (GW)")
    save_table(totals.sort_values(ascending=False).to_frame(), "shap_feature_totals")
    return lag_imp


def main() -> None:
    """M5 hattını çalıştırır: ayrıştırma, SARIMA seçimi, TimeSeriesSplit CV, test ve stres testi."""
    set_seed()
    torch.set_num_threads(4)
    t0 = time.time()
    df = build_daily()
    train, test, stress = split(df)
    mase_scale = float((train["load"] - train["load"].shift(7)).abs().mean())

    summary = {
        "Dönem": f"{df.index.min().date()} – {df.index.max().date()} ({len(df)} gün)",
        "Eğitim / test / stres": f"{len(train)} / {len(test)} / {len(stress)} gün",
        "Ortalama yük (GW)": f"{df['load'].mean():.2f} (min {df['load'].min():.1f}, "
                             f"maks {df['load'].max():.1f})",
        "Yük–sıcaklık korelasyonu (eğitim)": f"{train['load'].corr(train['temp']):.3f}",
        "MASE ölçeği (eğitimde mevsimsel naif MAE)": f"{mase_scale:.3f} GW",
    }
    plot_series(df)
    save_table(stationarity_table(train["load"]), "stationarity_tests")
    res, strength = decompose(train["load"])
    summary |= {f"Mevsimsellik gücü – {k}": f"{v:.3f}" for k, v in strength.items()}
    save_table(pd.DataFrame.from_dict(summary, orient="index", columns=["Değer"]), "data_summary")
    plot_decomposition(res)
    save_table(lag_correlations(train), "lag_correlations", floatfmt=".3f")

    print("SARIMA derecesi seçiliyor (36 aday, AIC)…", flush=True)
    grid = select_sarima_order(train)
    save_table(grid.head(10).astype({"order": str, "seasonal_order": str}), "sarima_order_search")
    order, seasonal = grid.loc[0, "order"], grid.loc[0, "seasonal_order"]

    factories = {
        "Mevsimsel naif (t−7)": SeasonalNaive,
        "SARIMAX": lambda: SarimaxModel(order, seasonal),
        "Prophet": ProphetModel,
        "LSTM": lambda: RNNForecaster("lstm"),
        "GRU": lambda: RNNForecaster("gru"),
    }
    print("TimeSeriesSplit çapraz doğrulama…", flush=True)
    cv = cross_validate(factories, train, mase_scale)

    print("Son modeller (2015–2018) ve test…", flush=True)
    models = {name: make().fit(train) for name, make in factories.items()}
    history = df.loc[:STRESS_END]
    test_table, test_preds = evaluate(models, history, test.index, mase_scale)
    test_table.insert(0, "Ufuk", ["1 gün"] * len(test_table))
    test_table.loc["Prophet", "Ufuk"] = "tüm yıl (gecikme kullanmaz)"
    save_table(cv.join(test_table), "model_comparison")
    stress_table, stress_preds = evaluate(models, history, stress.index, mase_scale)
    save_table(stress_table, "stress_test_2020")

    sarimax = models["SARIMAX"].res
    coef = pd.DataFrame({"Katsayı": sarimax.params, "Std. hata": sarimax.bse,
                         "p": sarimax.pvalues})
    save_table(coef, "sarimax_coefficients")
    (OUT / "settings.json").write_text(json.dumps({
        "sarima_order": order, "seasonal_order": seasonal,
        "rnn_window": 28, "rnn_hidden": 64,
        "best_epoch": {n: models[n].best_epoch_ for n in ("LSTM", "GRU")}}, indent=2,
        default=str))

    save_table(error_breakdown(history, test_preds, test.index), "error_by_day_type", floatfmt=".3f")
    plot_forecasts(history, test_preds, test.index, "forecast_test_2019", "Test 2019",
                   ("2019-11-15", "2019-12-31"))
    plot_forecasts(history, stress_preds, stress.index, "forecast_stress_2020",
                   "Stres testi 2020", ("2020-02-15", "2020-05-31"))

    best_dl = min(("LSTM", "GRU"), key=lambda n: float(cv.loc[n, "CV RMSE"].split(" ")[0]))
    print(f"SHAP (GradientExplainer) – {best_dl}…", flush=True)
    lag_imp = shap_lags(models[best_dl], history, train, test.index)
    save_table(lag_imp, "shap_lag_importance")
    print(f"Bitti: {time.time() - t0:.0f} sn. SARIMA{order}{seasonal}, en iyi DL: {best_dl}")


if __name__ == "__main__":
    main()
