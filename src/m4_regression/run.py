"""Modül 4 – Tablo regresyon (Ames Housing) uçtan uca çalıştırma.

    python -m src.m4_regression.run

Akış:
1. Temizlik, %80/%20 train/test ayrımı; De Cock aykırıları yalnızca train'den çıkarılır.
2. Hedef dağılımı (Box-Cox λ), çarpıklık ve VIF tanı tabloları (yalnızca train).
3. Her model için train üzerinde 5 katlı RandomizedSearchCV (ölçüt: RMSLE,
   yani log fiyattaki RMSE — pahalı ve ucuz evlerdeki göreli hatayı eşit tartar).
4. Test metrikleri dolar cinsinden: RMSE, MAE, MAPE, R², Düzeltilmiş R², RMSLE.
5. Hata analizi, SHAP ve Permutation Importance. En iyi model CV RMSLE'ye göre
   seçilir; test seti hiçbir seçimde kullanılmaz.
"""
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import Pool
from scipy.stats import boxcox, skew
from sklearn.base import clone
from sklearn.metrics import make_scorer
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split

from src.common.config import SEED, TABLES, set_seed
from src.common.explain import (permutation_table, plot_permutation,
                                plot_shap_summary)
from src.common.metrics import regression_metrics, rmsle
from src.common.plotting import NEUTRAL, SERIES, TEXT_2, savefig
from src.m4_regression import data
from src.m4_regression.models import MODELS
from src.m4_regression.preprocess import (build_linear_preprocessor, clean,
                                          column_groups,
                                          remove_training_outliers)

MODULE = "m4_regression"
OUT = TABLES / MODULE
RMSLE_SCORER = make_scorer(rmsle, greater_is_better=False)


def save_table(df: pd.DataFrame, name: str, floatfmt: str = ".4f") -> None:
    """Tabloyu hem CSV hem Markdown olarak modülün tablo klasörüne yazar."""
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv")
    (OUT / f"{name}.md").write_text(df.to_markdown(floatfmt=floatfmt))


def diagnostics(X_tr, y_tr, numeric, categorical, removed) -> None:
    """Hedef dağılımı, çarpıklık ve VIF tabloları (yalnızca eğitim verisi)."""
    lam = boxcox(y_tr)[1]
    summary = {
        "Gözlem (train, aykırılar çıkarıldıktan sonra)": len(X_tr),
        "Çıkarılan aykırılar (satır no)": ", ".join(map(str, removed)),
        "Sayısal / kategorik öznitelik": f"{len(numeric)} / {len(categorical)}",
        "SalePrice çarpıklığı": f"{skew(y_tr):.3f}",
        "log(SalePrice) çarpıklığı": f"{skew(np.log1p(y_tr)):.3f}",
        "Box-Cox λ (MLE)": f"{lam:.4f}",
    }
    save_table(pd.DataFrame.from_dict(summary, orient="index", columns=["Değer"]),
               "data_summary")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].hist(y_tr / 1000, bins=50, color=SERIES[0], edgecolor="white", linewidth=0.5)
    axes[0].set(title=f"SalePrice (çarpıklık {skew(y_tr):.2f})", xlabel="Bin $")
    axes[1].hist(np.log1p(y_tr), bins=50, color=SERIES[0], edgecolor="white", linewidth=0.5)
    axes[1].set(title=f"log(1 + SalePrice) (çarpıklık {skew(np.log1p(y_tr)):.2f})",
                xlabel="log fiyat")
    for ax in axes:
        ax.set_ylabel("Ev sayısı")
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"Hedef dağılımı – Box-Cox λ = {lam:.3f} ≈ 0, yani log dönüşümü",
                 fontweight="bold", y=1.04)
    savefig(fig, MODULE, "target_distribution")

    prep = build_linear_preprocessor(numeric, categorical).fit(X_tr, y_tr)
    num = prep.named_transformers_["num"]
    skewer, vif = num.named_steps["skewcorrector"], num.named_steps["vifselector"]
    imputed = pd.DataFrame(num.named_steps["simpleimputer"].transform(X_tr[numeric]),
                           columns=numeric)
    after = skewer.transform(imputed).skew()
    save_table(pd.DataFrame({"Çarpıklık (önce)": skewer.skew_before_[skewer.columns_],
                             "Çarpıklık (Yeo-Johnson sonrası)": after[skewer.columns_],
                             "λ": skewer.power_.lambdas_},
                            index=skewer.columns_).sort_values("Çarpıklık (önce)",
                                                               ascending=False),
               "skew_transform")
    save_table(pd.DataFrame(vif.dropped_, columns=["Çıkarılan öznitelik", "VIF (çıkarıldığında)"])
               .set_index("Çıkarılan öznitelik"), "vif_dropped", floatfmt=".1f")
    save_table(vif.vif_final_.sort_values(ascending=False).to_frame("VIF"),
               "vif_final", floatfmt=".2f")


def plot_pred_vs_actual(y_te, preds: dict) -> None:
    """Her model için test seti tahmin–gerçek saçılımını log eksende çizer."""
    fig, axes = plt.subplots(1, len(preds), figsize=(3.4 * len(preds), 3.6),
                             sharex=True, sharey=True)
    lo, hi = y_te.min() * 0.85, y_te.max() * 1.15
    for i, (ax, (name, p)) in enumerate(zip(axes, preds.items())):
        ax.plot([lo, hi], [lo, hi], color=NEUTRAL, linewidth=1, linestyle=":")
        ax.scatter(y_te, p, s=10, alpha=0.6, color=SERIES[i], edgecolors="none")
        ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), title=name,
               xlabel="Gerçek fiyat ($)")
    axes[0].set_ylabel("Tahmin ($)")
    fig.suptitle("Tahmin – gerçek (test, log eksen)", fontweight="bold", y=1.04)
    savefig(fig, MODULE, "pred_vs_actual")


def plot_residuals(y_te, pred, name: str) -> None:
    """En iyi modelin log artıklarını tahmine karşı ve histogram olarak çizer."""
    resid = np.log1p(y_te) - np.log1p(pred)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    ax1.scatter(pred, resid, s=10, alpha=0.6, color=SERIES[0], edgecolors="none")
    ax1.axhline(0, color=TEXT_2, linewidth=0.8)
    ax1.set(xscale="log", xlabel="Tahmin ($)", ylabel="log(gerçek) − log(tahmin)",
            title=f"Artıklar – {name}")
    ax2.hist(resid, bins=40, color=SERIES[0], edgecolor="white", linewidth=0.5)
    ax2.axvline(0, color=TEXT_2, linewidth=0.8)
    ax2.set(xlabel="log artık", ylabel="Ev sayısı", title="Artık dağılımı")
    ax2.grid(axis="x", visible=False)
    savefig(fig, MODULE, "residuals_best")


def error_analysis(X_te, y_te, pred) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hata analizi: mahalle bazında MAPE (n ≥ 5) ve en büyük yüzde hatalı 10 ev.

    Hatanın hangi alt gruplarda yoğunlaştığını göstermek için kullanılır.
    """
    frame = X_te.assign(Gerçek=y_te.values, Tahmin=pred,
                        **{"Mutlak % hata": 100 * np.abs(pred - y_te.values) / y_te.values})
    by_hood = (frame.groupby("Neighborhood")
                    .agg(n=("Gerçek", "size"), **{"Ort. fiyat": ("Gerçek", "mean"),
                                                  "MAPE (%)": ("Mutlak % hata", "mean")})
                    .query("n >= 5").sort_values("MAPE (%)", ascending=False))
    worst = (frame.sort_values("Mutlak % hata", ascending=False).head(10)
                  [["Neighborhood", "SaleCondition", "OverallQual", "GrLivArea",
                    "Gerçek", "Tahmin", "Mutlak % hata"]])
    return by_hood, worst


def main() -> None:
    """M4 hattını çalıştırır: bölme, aykırı temizliği, CV ile ayar, test metrikleri, XAI."""
    set_seed()
    t0 = time.time()
    X, y = clean(data.load())
    numeric, categorical = column_groups(X)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    X_tr, y_tr, removed = remove_training_outliers(X_tr, y_tr)
    diagnostics(X_tr, y_tr, numeric, categorical, removed)

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, cv_rows, best_params, fitted, preds, cv_score = {}, {}, {}, {}, {}, {}
    for name, (builder, space, n_iter) in MODELS.items():
        print(f"[{name}] arama ({n_iter} deneme × 5 kat)…", flush=True)
        search = RandomizedSearchCV(builder(numeric, categorical), space, n_iter=n_iter,
                                    scoring=RMSLE_SCORER, cv=cv, n_jobs=-1,
                                    random_state=SEED, refit=False)
        search.fit(X_tr, y_tr)
        i = search.best_index_
        cv_score[name] = -search.cv_results_["mean_test_score"][i]
        cv_rows[name] = {"CV RMSLE": f"{cv_score[name]:.4f} ± "
                                     f"{search.cv_results_['std_test_score'][i]:.4f}"}
        best_params[name] = {k.split("__")[-1]: v for k, v in search.best_params_.items()}

        pipe = builder(numeric, categorical).set_params(**search.best_params_)
        start = time.time()
        pipe.fit(X_tr, y_tr)
        fit_seconds = time.time() - start
        preds[name] = pipe.predict(X_te)
        fitted[name] = pipe
        rows[name] = regression_metrics(y_te, preds[name], n_features=X.shape[1])
        rows[name]["Eğitim süresi (sn)"] = fit_seconds
        print(f"    CV RMSLE = {cv_score[name]:.4f} | test RMSLE = {rows[name]['RMSLE']:.4f}",
              flush=True)

    lasso = fitted["Lasso"].named_steps["model"].regressor_
    best_params["Lasso"]["sıfır olmayan katsayı"] = (
        f"{int((lasso.coef_ != 0).sum())} / {lasso.coef_.size}")

    best = min(cv_score, key=cv_score.get)
    comparison = pd.DataFrame(rows).T
    comparison.insert(0, "CV RMSLE", pd.Series(cv_rows).map(lambda d: d["CV RMSLE"]))
    save_table(comparison, "model_comparison", floatfmt=",.4f")
    (OUT / "best_params.json").write_text(
        json.dumps(best_params, indent=2, ensure_ascii=False, default=float))

    by_hood, worst = error_analysis(X_te, y_te, preds[best])
    save_table(by_hood, "error_by_neighborhood", floatfmt=",.1f")
    save_table(worst, "largest_errors", floatfmt=",.1f")

    plot_pred_vs_actual(y_te, preds)
    plot_residuals(y_te, preds[best], best)

    print("SHAP hesaplanıyor…", flush=True)
    # SHAP değerleri standartlaştırılmış log ölçekte üretilir; hedefin standart
    # sapmasıyla çarpılınca log fiyat birimine döner (0,10 ≈ fiyatta %10,5 artış).
    cat_ttr = fitted["CatBoost"].named_steps["model"]
    sigma = cat_ttr.transformer_.named_steps["standardscaler"].scale_[0]
    cat_sk = cat_ttr.regressor_
    sv = cat_sk.model_.get_feature_importance(
        Pool(cat_sk.prepare(X_te), cat_features=categorical), type="ShapValues")[:, :-1] * sigma
    plot_shap_summary(sv, X_te, MODULE, "shap_catboost",
                      "SHAP özet grafiği – CatBoost (test, log fiyat birimi)")
    save_table(pd.Series(np.abs(sv).mean(axis=0), index=X_te.columns, name="Ort. |SHAP|")
               .sort_values(ascending=False).head(25).to_frame(), "shap_catboost_mean_abs")

    linear = min(["Ridge", "Lasso"], key=cv_score.get)
    lin = fitted[linear]
    lin_ttr = lin.named_steps["model"]
    lin_sigma = lin_ttr.transformer_.named_steps["standardscaler"].scale_[0]
    Z_tr = lin.named_steps["prep"].transform(X_tr)
    Z_te = lin.named_steps["prep"].transform(X_te)
    explainer = shap.LinearExplainer(lin_ttr.regressor_,
                                     shap.maskers.Independent(Z_tr, max_samples=1000))
    plot_shap_summary(explainer.shap_values(Z_te) * lin_sigma, Z_te, MODULE, "shap_linear",
                      f"SHAP özet grafiği – {linear} (test, log fiyat birimi)")

    print("Permutation importance hesaplanıyor…", flush=True)
    means, stds = permutation_table(fitted, X_te, y_te, scoring=RMSLE_SCORER)
    save_table(means, "permutation_importance")
    plot_permutation(means, stds, MODULE, "RMSLE",
                     xlabel="Karıştırınca RMSLE artışı (ortalama ± std, 10 tekrar)")

    print(f"Bitti: {time.time() - t0:.0f} sn. CV'ye göre en iyi: {best}")


if __name__ == "__main__":
    main()
