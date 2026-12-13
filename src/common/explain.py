"""Açıklanabilirlik yardımcıları: Permutation Importance ve SHAP grafikleri."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.common.config import SEED
from src.common.plotting import SERIES, TEXT_2, savefig


def permutation_table(models: dict, X, y, scoring, n_repeats: int = 10):
    """Her model için ham öznitelikler üzerinde permutation importance.

    Bütün pipeline'a (ön işleme + model) uygulandığından önem değerleri
    kodlanmış sütunlara değil, orijinal özniteliklere aittir.
    Dönüş: (ortalamalar, standart sapmalar); satır = öznitelik, sütun = model.
    Değer = karıştırınca skordaki düşüş (skor "büyük daha iyi" yönündedir).
    """
    means, stds = {}, {}
    for name, model in models.items():
        result = permutation_importance(model, X, y, scoring=scoring,
                                        n_repeats=n_repeats, random_state=SEED,
                                        n_jobs=-1)
        means[name] = pd.Series(result.importances_mean, index=X.columns)
        stds[name] = pd.Series(result.importances_std, index=X.columns)
    table = pd.DataFrame(means)
    order = table.mean(axis=1).sort_values(ascending=False).index
    return table.loc[order], pd.DataFrame(stds).loc[order]


def plot_permutation(means: pd.DataFrame, stds: pd.DataFrame, module: str,
                     metric_label: str, top: int = 12, xlabel: str | None = None):
    """Modelleri yan yana gösteren yatay çubuk grafik (en önemli `top` öznitelik)."""
    means, stds = means.head(top)[::-1], stds.head(top)[::-1]
    n_models = means.shape[1]
    height = 0.8 / n_models
    y = np.arange(len(means))
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(means) + 1.2))
    for i, name in enumerate(means.columns):
        ax.barh(y + i * height - 0.4 + height / 2, means[name], height=height * 0.9,
                xerr=stds[name], color=SERIES[i], label=name,
                error_kw={"ecolor": TEXT_2, "elinewidth": 0.8, "capsize": 0})
    ax.set_yticks(y, means.index)
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    ax.set_xlabel(xlabel or f"Karıştırınca {metric_label} kaybı (ortalama ± std, 10 tekrar)")
    ax.set_title("Permutation Importance (test seti)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    return savefig(fig, module, "permutation_importance")


def plot_shap_summary(shap_values, X_transformed: pd.DataFrame, module: str,
                      name: str, title: str, max_display: int = 15):
    """SHAP özet (beeswarm) grafiği."""
    import shap

    shap.summary_plot(shap_values, X_transformed, max_display=max_display,
                      show=False, plot_size=(8, 0.4 * max_display + 1.5))
    fig = plt.gcf()
    fig.axes[0].set_title(title)
    return savefig(fig, module, name)
