"""Modül 6 – Panel veri analizi (Dünya Bankası WDI) uçtan uca çalıştırma.

    python -m src.m6_panel.run

İki bölüm:
A. Ekonometrik çıkarım (tüm örneklem 2001–2023): Pooled OLS, iki yönlü FE, RE;
   panel R²'leri (within/between/overall), AIC/BIC, F (havuzlanabilirlik),
   Hausman ve Mundlak testleri, yıl etkileri.
B. Tahmin değerlendirmesi (train 2001–2018 → test 2019–2023): dört model,
   genişleyen pencereli zaman CV'si, panel RMSE, SHAP ve Permutation Importance.
"""
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.patches import Patch

from src.common.config import SEED, TABLES, set_seed
from src.common.explain import plot_permutation, plot_shap_summary
from src.common.plotting import GRID, NEUTRAL, SERIES, TEXT, TEXT_2, savefig
from src.m6_panel import data
from src.m6_panel.models import (FEPredictor, PanelGBM, PooledPredictor,
                                 REPredictor, expanding_cv_rmse, fit_fe,
                                 fit_pooled, fit_re, hausman,
                                 information_criteria, mundlak, panel_r2,
                                 systematic_fit, tune_gbm)
from src.m6_panel.preprocess import (ENTITY, REGRESSORS, TARGET, TIME,
                                     balance_report, prepare_full,
                                     prepare_split)

MODULE = "m6_panel"
OUT = TABLES / MODULE
SHOW_COUNTRIES = ["TUR", "DEU", "USA", "IRL", "GRC", "KOR"]


def save_table(df: pd.DataFrame, name: str, floatfmt: str = ".4f") -> None:
    """Tabloyu hem CSV hem Markdown olarak modülün tablo klasörüne yazar."""
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv")
    (OUT / f"{name}.md").write_text(df.to_markdown(floatfmt=floatfmt))


def stars(p: float) -> str:
    """p değerini anlamlılık yıldızına çevirir (*** <0,01, ** <0,05, * <0,1)."""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


# --------------------------------------------------------------------------- #
# A. Ekonometri
# --------------------------------------------------------------------------- #
def plot_missing_pattern(filled: pd.DataFrame, status: pd.DataFrame) -> None:
    """secondary_enrollment eksik yıllarının nasıl doldurulduğunu ülke × yıl ızgarasında gösterir."""
    states = ["observed", "interpolated", "edge", "missing"]
    labels = ["Gözlenen", "İç interpolasyon", "Kenar doldurma (≤2 yıl)", "Eksik → satır düştü"]
    colors = [GRID, SERIES[0], SERIES[1], SERIES[7]]
    grid = (filled.assign(s=status["secondary_enrollment"].map(states.index))
                  .pivot(index=ENTITY, columns=TIME, values="s"))
    fig, ax = plt.subplots(figsize=(10, 8))
    from matplotlib.colors import ListedColormap
    ax.imshow(grid.to_numpy(), cmap=ListedColormap(colors), vmin=0, vmax=3, aspect="auto")
    ax.set_yticks(range(len(grid)), grid.index, fontsize=8)
    ax.set_xticks(range(0, grid.shape[1], 2), grid.columns[::2], fontsize=8)
    ax.grid(False)
    ax.set_title("secondary_enrollment – eksik yılların işlenmesi (tüm örneklem)")
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)],
              loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=4)
    savefig(fig, MODULE, "missing_pattern")


def econometrics(full: pd.DataFrame) -> dict:
    """Pooled, FE ve RE modellerini tahmin eder; F, Hausman ve Mundlak testlerini raporlar.

    Katsayı tablosu, uyum istatistikleri ve spesifikasyon testleri tabloya yazılır.
    """
    d = full.set_index([ENTITY, TIME]).sort_index()
    y = d[TARGET]
    results = {"Pooled OLS": fit_pooled(full), "Sabit Etkiler (FE)": fit_fe(full),
               "Rassal Etkiler (RE)": fit_re(full)}

    coef_rows, numeric = {}, {}
    for name, res in results.items():
        coef_rows[name] = [f"{res.params[v]:.3f}{stars(res.pvalues[v])} ({res.std_errors[v]:.3f})"
                           for v in REGRESSORS]
        numeric[name] = res.params[REGRESSORS]
    coef = pd.DataFrame(coef_rows, index=REGRESSORS)
    coef.loc["Yıl etkileri"] = ["evet"] * 3
    coef.loc["Ülke etkileri"] = ["yok", "sabit (within)", "rassal (GLS)"]
    save_table(coef, "coefficients")

    n_entities = d.index.get_level_values(ENTITY).nunique()
    fit_rows = {}
    for name, res in results.items():
        fitted = res.fitted_values.iloc[:, 0]
        if name != "Pooled OLS":
            fitted = fitted + res.estimated_effects.iloc[:, 0]
        k = len(res.params) + {"Pooled OLS": 1, "Sabit Etkiler (FE)": n_entities + 1,
                               "Rassal Etkiler (RE)": 2}[name]
        fit_rows[name] = {**panel_r2(y, systematic_fit(res)),
                          **information_criteria(y, fitted, k),
                          "Parametre sayısı (k)": k, "Gözlem": len(y)}
    save_table(pd.DataFrame(fit_rows).T, "fit_statistics", floatfmt=".3f")

    fe = results["Sabit Etkiler (FE)"]
    h, m = hausman(full), mundlak(full)
    tests = pd.DataFrame({
        "F (havuzlanabilirlik, H₀: tüm αᵢ = 0)": {
            "İstatistik": fe.f_pooled.stat, "sd": f"{fe.f_pooled.df}, {fe.f_pooled.df_denom}",
            "p": fe.f_pooled.pval, "Karar": "Ülke etkileri var → Pooled OLS reddedilir"
            if fe.f_pooled.pval < 0.05 else "Pooled OLS yeterli"},
        "Hausman (H₀: RE tutarlı)": {
            "İstatistik": h["istatistik"], "sd": h["sd"], "p": h["p"],
            "Karar": ("FE seçilir" if h["p"] < 0.05 else "RE seçilir")
            + ("" if h["fark matrisi pozitif tanımlı"] else
               " (V_FE − V_RE pozitif tanımlı değil; genelleştirilmiş ters kullanıldı)")},
        "Mundlak, kümeye dayanıklı (H₀: RE tutarlı)": {
            "İstatistik": m["istatistik"], "sd": m["sd"], "p": m["p"],
            "Karar": "FE seçilir" if m["p"] < 0.05 else "RE seçilir"},
    }).T
    save_table(tests, "specification_tests", floatfmt=".4g")

    # Katsayı grafiği: FE ve RE, %95 GA (kümeye dayanıklı)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    yy = np.arange(len(REGRESSORS))
    for i, name in enumerate(["Sabit Etkiler (FE)", "Rassal Etkiler (RE)"]):
        res = results[name]
        ci = res.conf_int().loc[REGRESSORS]
        off = -0.15 + 0.3 * i
        ax.errorbar(res.params[REGRESSORS], yy + off,
                    xerr=[res.params[REGRESSORS] - ci.iloc[:, 0], ci.iloc[:, 1] - res.params[REGRESSORS]],
                    fmt="o", color=SERIES[i + 1], ecolor=SERIES[i + 1], elinewidth=1.5,
                    markersize=6, capsize=0, label=name)
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    ax.set_yticks(yy, REGRESSORS)
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("Katsayı (yüzde puan büyüme; %95 GA, ülke kümeli; symlog eksen)")
    ax.set_title("FE ve RE katsayıları (tüm örneklem)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left")
    savefig(fig, MODULE, "coefficients_fe_re")

    # Yıl etkileri λₜ (FE, 2001 = 0)
    years = sorted(d.index.get_level_values(TIME).unique())
    lam = [0.0] + [fe.params[f"yıl_{t}"] for t in years[1:]]
    ci = fe.conf_int()
    lo = [0.0] + [ci.loc[f"yıl_{t}"].iloc[0] for t in years[1:]]
    hi = [0.0] + [ci.loc[f"yıl_{t}"].iloc[1] for t in years[1:]]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.fill_between(years, lo, hi, color=SERIES[1], alpha=0.15, linewidth=0)
    ax.plot(years, lam, marker="o", markersize=5, color=SERIES[1])
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    for t in (2009, 2020, 2021):
        i = years.index(t)
        ax.annotate(str(t), (t, lam[i]), textcoords="offset points",
                    xytext=(0, -14 if lam[i] < 0 else 8), ha="center", fontsize=9, color=TEXT)
    ax.set(title="Yıl etkileri λₜ – iki yönlü FE (2001 = 0, %95 GA)",
           ylabel="Büyümeye katkı (yüzde puan)")
    savefig(fig, MODULE, "year_effects")
    return {"hausman": h, "mundlak": m}


# --------------------------------------------------------------------------- #
# B. Tahmin
# --------------------------------------------------------------------------- #
def predictive_metrics(df: pd.DataFrame, pred: np.ndarray) -> dict:
    """Test seti metrikleri. R²'ler burada 1 − SSE/SST biçimindedir (tahmin
    gücü; yanlılığı da cezalandırır, negatif olabilir)."""
    y = df[TARGET].to_numpy()
    g = df[ENTITY].to_numpy()
    frame = pd.DataFrame({"y": y, "p": pred, "g": g, "t": df[TIME].to_numpy()})
    err = frame.y - frame.p
    r2 = lambda a, b: 1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2)
    ym, pm = frame.groupby("g").y.transform("mean"), frame.groupby("g").p.transform("mean")
    means = frame.groupby("g")[["y", "p"]].mean()
    calm = ~frame.t.isin([2020, 2021])
    return {
        "RMSE": np.sqrt(np.mean(err ** 2)),
        "MAE": np.mean(np.abs(err)),
        "Ülke ort. RMSE": frame.assign(e2=err ** 2).groupby("g").e2.mean().pipe(np.sqrt).mean(),
        "RMSE (2020–21 hariç)": np.sqrt(np.mean(err[calm] ** 2)),
        "Test R² (overall)": r2(frame.y, frame.p),
        "Test R² (within)": r2(frame.y - ym, frame.p - pm),
        "Test R² (between)": r2(means.y, means.p),
    }


def plot_country_paths(full, test, preds) -> None:
    """Seçili ülkelerde gerçek büyüme ile modellerin 2019–2023 tahminlerini çizer."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True)
    hist = full[full[TIME] >= 2010]
    for ax, c in zip(axes.ravel(), SHOW_COUNTRIES):
        h = hist[hist[ENTITY] == c]
        ax.plot(h[TIME], h[TARGET], color=TEXT, linewidth=1.5, label="Gerçek")
        mask = (test[ENTITY] == c).to_numpy()
        for i, (name, p) in enumerate(preds.items()):
            ax.plot(test[TIME][mask], p[mask], color=SERIES[i], linewidth=1.8,
                    marker="o", markersize=4, label=name)
        ax.axvspan(2018.5, 2023.5, color=GRID, alpha=0.5, linewidth=0)
        ax.axhline(0, color=TEXT_2, linewidth=0.6)
        ax.set_title(c)
        ax.set_xticks([2010, 2014, 2018, 2022])
    for ax in axes[:, 0]:
        ax.set_ylabel("Kişi başı GSYH büyümesi (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Test dönemi tahminleri (gri alan = 2019–2023)", fontweight="bold", y=1.0)
    fig.subplots_adjust(bottom=0.13)
    savefig(fig, MODULE, "country_paths")


def permutation(models: dict, test: pd.DataFrame, n_repeats: int = 10):
    """Ham regresörler üzerinde permutation importance (RMSE artışı).

    Değerler ülke İÇİNDE (yıllar arasında) karıştırılır. Ülkeler arasında
    karıştırmak bir ülkeye başka ülkenin düzeyini atar; FE bunu dev bir
    within sapması olarak okur ve önemi yapay biçimde şişirir. Ülke içi
    karıştırma düzeyleri korur, yalnızca zaman içindeki bilgiyi bozar.
    """
    rng = np.random.default_rng(SEED)
    y = test[TARGET].to_numpy()
    rmse = lambda p: np.sqrt(np.mean((y - p) ** 2))
    means, stds = {}, {}
    for name, model in models.items():
        base = rmse(model.predict(test))
        drops = {v: [] for v in REGRESSORS}
        for v in REGRESSORS:
            for _ in range(n_repeats):
                shuffled = test.copy()
                shuffled[v] = shuffled.groupby(ENTITY)[v].transform(
                    lambda s: rng.permutation(s.to_numpy()))
                drops[v].append(rmse(model.predict(shuffled)) - base)
        means[name] = pd.Series({v: np.mean(d) for v, d in drops.items()})
        stds[name] = pd.Series({v: np.std(d) for v, d in drops.items()})
    table = pd.DataFrame(means)
    order = table.mean(axis=1).sort_values(ascending=False).index
    return table.loc[order], pd.DataFrame(stds).loc[order]


def main() -> None:
    """M6 hattını çalıştırır: ekonometri ve testler, ardından zamana göre bölünmüş tahmin deneyi."""
    set_seed()
    t0 = time.time()
    panel = data.load()

    # --- A. Ekonometri ---
    full, status, filled = prepare_full(panel)
    balance = pd.DataFrame({"Ham panel": balance_report(panel),
                            "Model örneklemi": balance_report(full)})
    save_table(balance, "panel_balance")
    save_table(pd.DataFrame({c: status[c].value_counts() for c in status}).fillna(0)
               .astype(int), "missing_fill_counts")
    plot_missing_pattern(filled, status)
    print("Ekonometrik modeller ve testler…", flush=True)
    tests = econometrics(full)

    # --- B. Tahmin ---
    train, test = prepare_split(panel)
    save_table(pd.DataFrame({"Train": balance_report(train), "Test": balance_report(test)}),
               "split_balance")
    print("Panel GBM ayarlanıyor (genişleyen pencere CV)…", flush=True)
    gbm_params, gbm_cv = tune_gbm(train, n_iter=30)
    makers = {"Pooled OLS": PooledPredictor, "Sabit Etkiler (FE)": FEPredictor,
              "Rassal Etkiler (RE)": REPredictor,
              "Panel GBM": lambda: PanelGBM(**gbm_params)}

    rows, fitted, preds = {}, {}, {}
    for name, make in makers.items():
        cv = gbm_cv if name == "Panel GBM" else expanding_cv_rmse(make, train)
        fitted[name] = make().fit(train)
        preds[name] = fitted[name].predict(test)
        rows[name] = {"CV RMSE (genişleyen pencere)": f"{cv.mean():.3f} ± {cv.std():.3f}",
                      **predictive_metrics(test, preds[name])}
    save_table(pd.DataFrame(rows).T, "predictive_comparison", floatfmt=".3f")
    by_year = pd.DataFrame({n: pd.Series(test[TARGET].to_numpy() - p, index=test[TIME].to_numpy())
                            .pow(2).groupby(level=0).mean().pow(0.5) for n, p in preds.items()})
    by_year.index.name = "Yıl"
    save_table(by_year, "rmse_by_year", floatfmt=".2f")
    (OUT / "gbm_params.json").write_text(json.dumps(gbm_params, indent=2, default=float))
    plot_country_paths(full, test, preds)

    print("SHAP ve Permutation Importance…", flush=True)
    gbm = fitted["Panel GBM"]
    Xg = gbm.features(test)
    sv = shap.TreeExplainer(gbm.model).shap_values(Xg)
    plot_shap_summary(sv, Xg, MODULE, "shap_panel_gbm",
                      "SHAP özet grafiği – Panel GBM (test, yüzde puan büyüme)")
    save_table(pd.Series(np.abs(sv).mean(axis=0), index=Xg.columns, name="Ort. |SHAP|")
               .sort_values(ascending=False).to_frame(), "shap_gbm_mean_abs")

    # FE doğrusal olduğundan SHAP kapalı formdadır: φᵢⱼ = βⱼ (x̃ᵢⱼ − E[x̃ⱼ]).
    fe = fitted["Sabit Etkiler (FE)"]
    Xw = fe.within(test)
    phi = (Xw - Xw.mean()) * fe.beta
    plot_shap_summary(phi.to_numpy(), Xw, MODULE, "shap_fe",
                      "SHAP özet grafiği – FE (within dönüşümlü test verisi, yüzde puan)")

    means, stds = permutation(fitted, test)
    save_table(means, "permutation_importance", floatfmt=".3f")
    plot_permutation(means, stds, MODULE, "RMSE", top=11,
                     xlabel="Ülke içi karıştırınca RMSE artışı (yüzde puan; ort. ± std, 10 tekrar)")

    h = tests["hausman"]
    print(f"Bitti: {time.time() - t0:.0f} sn. Hausman χ²({h['sd']}) = {h['istatistik']:.1f}, "
          f"p = {h['p']:.2g}")


if __name__ == "__main__":
    main()
