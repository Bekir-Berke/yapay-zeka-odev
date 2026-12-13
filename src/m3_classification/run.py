"""Modül 3 – Tablo sınıflandırma (Bank Marketing) uçtan uca çalıştırma.

    python -m src.m3_classification.run

Akış:
1. Temizlik ve tabakalı (stratified) %80/%20 train/test ayrımı.
2. Her model × {SMOTE ile, SMOTE'suz} için train üzerinde 5 katlı
   RandomizedSearchCV (ölçüt: PR-AUC). SMOTE'lu varyantta SMOTE'un oranı ve
   komşu sayısı da aranır. SMOTE'suz varyant yalnızca karşılaştırma
   (ablation) içindir ve ayrı ayarlanır ki karşılaştırma adil olsun.
3. En iyi ayarlarla out-of-fold olasılıklar → F1'i en yüksek yapan karar eşiği
   (test setine bakılmadan seçilir).
4. Tüm train ile son fit → test metrikleri.
5. Ana modeller SMOTE'lu varyantlardır. SMOTE olasılıkları şişirdiği için
   Log-Loss ayrıca öncül (prior) düzeltmesiyle de raporlanır.
6. Hata analizi, SHAP ve Permutation Importance ana modeller üzerinde yapılır.
   En iyi ana model CV PR-AUC'ye göre seçilir; test seti hiçbir seçimde
   kullanılmaz.
"""
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.lines import Line2D
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             log_loss, precision_recall_curve, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)

from src.common.config import SEED, TABLES, set_seed
from src.common.explain import (permutation_table, plot_permutation,
                                plot_shap_summary)
from src.common.metrics import (best_f1_threshold, classification_metrics,
                                prior_correct)
from src.common.plotting import NEUTRAL, SERIES, savefig
from src.m3_classification import data
from src.m3_classification.models import MODELS, SMOTE_SPACE, make_pipeline
from src.m3_classification.preprocess import clean

MODULE = "m3_classification"
OUT = TABLES / MODULE
VARIANTS = {"SMOTE ile": True, "SMOTE'suz": False}
MAIN = "SMOTE ile"  # ana modeller; ödev SMOTE'u zorunlu tutar


def save_table(df: pd.DataFrame, name: str, floatfmt: str = ".4f") -> None:
    """Tabloyu hem CSV hem Markdown olarak modülün tablo klasörüne yazar."""
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv")
    (OUT / f"{name}.md").write_text(df.to_markdown(floatfmt=floatfmt))


def data_summary(X, y_tr, y_te) -> None:
    """Gözlem sayısı, pozitif oran ve eksik değer özetini tabloya yazar."""
    rows = {
        "Gözlem (toplam)": len(X),
        "Gözlem (train / test)": f"{len(y_tr)} / {len(y_te)}",
        "Öznitelik": X.shape[1],
        "Pozitif oran (train)": f"{y_tr.mean():.3%}",
        "Pozitif oran (test)": f"{y_te.mean():.3%}",
        "Eksik job": int(X["job"].isna().sum()),
        "Eksik education": int(X["education"].isna().sum()),
    }
    save_table(pd.DataFrame.from_dict(rows, orient="index", columns=["Değer"]),
               "data_summary")


def oof_with_folds(pipe, X, y, cv):
    """Out-of-fold olasılıklar ve kat başına ROC-AUC / PR-AUC."""
    proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba",
                              n_jobs=-1)[:, 1]
    folds = [(roc_auc_score(y.iloc[v], proba[v]),
              average_precision_score(y.iloc[v], proba[v]))
             for _, v in cv.split(X, y)]
    return proba, np.array(folds)


def plot_curves(y_te, probas: dict) -> None:
    """Renk = model, çizgi tipi = örnekleme (ana model düz, karşılaştırma kesikli)."""
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.8))
    models = list(MODELS)
    for (name, variant), p in probas.items():
        style = {"color": SERIES[models.index(name)],
                 "linestyle": "-" if variant == MAIN else "--",
                 "linewidth": 2 if variant == MAIN else 1.5}
        fpr, tpr, _ = roc_curve(y_te, p)
        prec, rec, _ = precision_recall_curve(y_te, p)
        ax_roc.plot(fpr, tpr, **style)
        ax_pr.plot(rec, prec, **style)
    ax_roc.plot([0, 1], [0, 1], ":", color=NEUTRAL, linewidth=1)
    ax_pr.axhline(y_te.mean(), linestyle=":", color=NEUTRAL, linewidth=1)
    ax_pr.text(0.02, y_te.mean() - 0.045, f"rastgele = {y_te.mean():.3f}",
               ha="left", color=NEUTRAL, fontsize=9)
    ax_roc.set(xlabel="Yanlış pozitif oranı", ylabel="Recall", title="ROC eğrisi (test)")
    ax_pr.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1),
              title="Precision-Recall eğrisi (test)")
    handles = [Line2D([], [], color=SERIES[i], label=m) for i, m in enumerate(models)]
    handles += [Line2D([], [], color=NEUTRAL, linestyle="-", label="SMOTE ile (ana)"),
                Line2D([], [], color=NEUTRAL, linestyle="--", label="SMOTE'suz")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(bottom=0.2)
    savefig(fig, MODULE, "roc_pr_curves")


def plot_confusions(y_te, probas: dict, thresholds: dict) -> None:
    """Her model/varyant için seçilen eşikte karışıklık matrisini çizer."""
    fig, axes = plt.subplots(1, len(probas), figsize=(4 * len(probas) + 1, 3.8))
    for i, (ax, (key, p)) in enumerate(zip(axes, probas.items())):
        cm = confusion_matrix(y_te, (p >= thresholds[key]).astype(int))
        row_pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
        for (r, c), n in np.ndenumerate(cm):
            ax.text(c, r, f"{n}\n({row_pct[r, c]:.0%})", ha="center", va="center",
                    color="white" if row_pct[r, c] > 0.5 else "#191919")
        ax.set_xticks([0, 1], ["Tahmin: hayır", "Tahmin: evet"])
        ax.set_yticks([0, 1], ["Gerçek: hayır", "Gerçek: evet"] if i == 0 else ["", ""])
        ax.tick_params(axis="y", length=0 if i else 3.5)
        ax.set_title(f"{key[0]} ({key[1]})\neşik = {thresholds[key]:.2f}")
        ax.grid(False)
    savefig(fig, MODULE, "confusion_matrices")


def error_analysis(X_te, y_te, proba, threshold) -> pd.DataFrame:
    """Seçilen en iyi modelin segment bazında hataları."""
    pred = (proba >= threshold).astype(int)
    frame = X_te.assign(y=y_te.values, pred=pred,
                        age_group=pd.cut(X_te["age"], [0, 25, 35, 50, 60, 120],
                                         labels=["≤25", "26–35", "36–50", "51–60", "60+"]))
    rows = []
    for col in ["poutcome", "contact", "age_group"]:
        for level, g in frame.groupby(col, observed=True):
            tp = int(((g.pred == 1) & (g.y == 1)).sum())
            rows.append({
                "Segment": f"{col} = {level}",
                "n": len(g),
                "Pozitif oran": g.y.mean(),
                "Recall": tp / max(g.y.sum(), 1),
                "Precision": tp / max(g.pred.sum(), 1),
                "Yanlış negatif": int(((g.pred == 0) & (g.y == 1)).sum()),
                "Yanlış pozitif": int(((g.pred == 1) & (g.y == 0)).sum()),
            })
    return pd.DataFrame(rows).set_index("Segment")


def transformed(pipe, X) -> pd.DataFrame:
    """Hattın ön işleme adımının çıktısını öznitelik adlarıyla DataFrame olarak döndürür."""
    prep = pipe.named_steps["prep"]
    return pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out(),
                        index=X.index)


def main() -> None:
    """M3 hattını çalıştırır: SMOTE'lu/SMOTE'suz modeller, CV, eşik seçimi, SHAP."""
    set_seed()
    t0 = time.time()
    X, y = clean(data.load())
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=SEED)
    data_summary(X, y_tr, y_te)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_ratio = y_tr.mean() / (1 - y_tr.mean())  # pozitif/negatif oranı

    test_rows, cv_rows, best_params = {}, {}, {}
    fitted, probas, thresholds, cv_pr = {}, {}, {}, {}

    for name, (clf, space, n_iter) in MODELS.items():
        for variant, smote in VARIANTS.items():
            key = (name, variant)
            # SMOTE'lu aramada iki boyut daha var; deneme sayısı buna göre artar.
            space_v = {**space, **SMOTE_SPACE} if smote else space
            n_iter_v = n_iter + 10 if smote else n_iter
            print(f"[{name} | {variant}] arama ({n_iter_v} deneme × 5 kat)…", flush=True)
            search = RandomizedSearchCV(make_pipeline(clone(clf), smote), space_v,
                                        n_iter=n_iter_v, scoring="average_precision",
                                        cv=cv, n_jobs=-1, random_state=SEED,
                                        refit=False)
            search.fit(X_tr, y_tr)
            params = search.best_params_
            best_params[f"{name} | {variant}"] = {
                k.removeprefix("model__"): v for k, v in params.items()}

            pipe = make_pipeline(clone(clf), smote).set_params(**params)
            oof, folds = oof_with_folds(pipe, X_tr, y_tr, cv)
            thresholds[key] = best_f1_threshold(y_tr, oof)
            cv_pr[key] = folds[:, 1].mean()
            cv_rows[key] = {
                "CV ROC-AUC": f"{folds[:, 0].mean():.4f} ± {folds[:, 0].std():.4f}",
                "CV PR-AUC": f"{folds[:, 1].mean():.4f} ± {folds[:, 1].std():.4f}"}

            start = time.time()
            pipe.fit(X_tr, y_tr)
            fit_seconds = time.time() - start
            probas[key] = pipe.predict_proba(X_te)[:, 1]
            fitted[key] = pipe
            row = classification_metrics(y_te, probas[key], thresholds[key])
            row["Ort. tahmin olasılığı"] = probas[key].mean()
            resampled_ratio = (pipe.named_steps["smote"].sampling_strategy
                               if smote else train_ratio)
            corrected = prior_correct(probas[key], train_ratio, resampled_ratio)
            row["Log-Loss (öncül düzeltmeli)"] = log_loss(y_te, corrected)
            row["Ort. düzeltilmiş olasılık"] = corrected.mean()
            row["Eğitim süresi (sn)"] = fit_seconds
            test_rows[key] = row
            print(f"    CV PR-AUC = {cv_pr[key]:.4f} | test PR-AUC = {row['PR-AUC']:.4f}",
                  flush=True)

    # Ana modeller SMOTE'lu varyantlar; aralarından en iyisi CV'ye göre seçilir.
    selected = {name: (name, MAIN) for name in MODELS}
    best = max(selected.values(), key=cv_pr.get)

    # --- Tablolar ---
    def frame(rows):
        """Satır sözlüğünü (Model, Örnekleme) indeksli tabloya çevirir."""
        df = pd.DataFrame(rows).T
        df.index.names = ["Model", "Örnekleme"]
        return df

    comparison = frame(test_rows)
    comparison["Rol"] = ["Ana model" if k in selected.values() else "Karşılaştırma"
                         for k in comparison.index]
    save_table(comparison, "model_comparison")
    save_table(frame(cv_rows), "cv_scores")
    (OUT / "best_params.json").write_text(
        json.dumps(best_params, indent=2, ensure_ascii=False, default=float))
    save_table(error_analysis(X_te, y_te, probas[best], thresholds[best]),
               "error_analysis")

    # --- Grafikler ---
    plot_curves(y_te, probas)
    chosen = {k: probas[k] for k in selected.values()}
    plot_confusions(y_te, chosen, thresholds)

    print("SHAP hesaplanıyor…", flush=True)
    lgbm_key = selected["LightGBM"]
    lgbm = fitted[lgbm_key]
    Xt_te = transformed(lgbm, X_te)
    sv = shap.TreeExplainer(lgbm.named_steps["model"]).shap_values(Xt_te)
    sv = sv[1] if isinstance(sv, list) else sv
    plot_shap_summary(sv, Xt_te, MODULE, "shap_lightgbm",
                      f"SHAP özet grafiği – LightGBM, {lgbm_key[1]} (test, log-odds)")
    save_table(pd.Series(np.abs(sv).mean(axis=0), index=Xt_te.columns,
                         name="Ort. |SHAP|").sort_values(ascending=False).to_frame(),
               "shap_lightgbm_mean_abs")

    lr_key = selected["Lojistik Regresyon"]
    logreg = fitted[lr_key]
    Xt_te_lr = transformed(logreg, X_te)
    background = transformed(logreg, X_tr).sample(1000, random_state=SEED)
    explainer = shap.LinearExplainer(
        logreg.named_steps["model"],
        shap.maskers.Independent(background, max_samples=1000))
    plot_shap_summary(explainer.shap_values(Xt_te_lr), Xt_te_lr, MODULE, "shap_logreg",
                      f"SHAP özet grafiği – Lojistik Regresyon, {lr_key[1]} (test, log-odds)")

    print("Permutation importance hesaplanıyor…", flush=True)
    means, stds = permutation_table({k[0]: fitted[k] for k in selected.values()},
                                    X_te, y_te, scoring="average_precision")
    save_table(means, "permutation_importance")
    plot_permutation(means, stds, MODULE, "PR-AUC")

    print(f"Bitti: {time.time() - t0:.0f} sn. Seçilenler: {list(selected.values())}. "
          f"CV'ye göre en iyi ana model: {best}")


if __name__ == "__main__":
    main()
