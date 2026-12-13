"""Modül 1 – Sinyal (MIT-BIH aritmi, atım sınıflandırma) uçtan uca çalıştırma.

    python -m src.m1_signal.run

Akış:
1. Filtre tasarımı: frekans yanıtı, güç spektrumu (Welch) ve spektrogram (STFT).
2. Filtre değerlendirmesi: bilinen gürültü eklenmiş EKG'de SNR, spektral
   yakınsama ve DTW (Butterworth 2./4. derece ve dalgacık eşikleme).
3. Atım pencereleri (0,7 s) + RR öznitelikleri; FFT/dalgacık öznitelikleri.
4. Random Forest (kayıt-gruplu CV ile ayar) ve 1D-CNN; hasta-arası DS1 → DS2 testi.
5. Sızıntı gösterimi: rastgele atım bölmesiyle aynı model (yalnızca karşılaştırma).
6. Açıklanabilirlik: FFT bant örtme (her iki model) ve öznitelik grubu permütasyonu.
"""
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfreqz, spectrogram, welch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

from src.common.config import SEED, TABLES, set_seed
from src.common.plotting import GRID, NEUTRAL, SERIES, TEXT, TEXT_2, savefig
from src.m1_signal import denoise
from src.m1_signal.data import load_record
from src.m1_signal.models import (CNNClassifier, make_rf,
                                  patient_validation_split, tune_rf)
from src.m1_signal.preprocess import (BAND, CLASSES, DS1, DS2, FS, POST, PRE,
                                      band_stop, bandpass, feature_group,
                                      handcrafted, load_beats, mlii)

MODULE = "m1_signal"
OUT = TABLES / MODULE
OCCLUSION_BANDS = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 40), (40, 180)]


def save_table(df: pd.DataFrame, name: str, floatfmt: str = ".4f") -> None:
    """Tabloyu hem CSV hem Markdown olarak modülün tablo klasörüne yazar."""
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv")
    (OUT / f"{name}.md").write_text(df.to_markdown(floatfmt=floatfmt))


# --------------------------------------------------------------------------- #
# 1. Filtre ve spektral analiz grafikleri
# --------------------------------------------------------------------------- #
def plot_filter_and_spectra(record: str = "105") -> None:
    """Butterworth filtre yanıtını ve ham/filtreli sinyalin güç spektrumunu çizer."""
    signal, _ = load_record(record)
    raw = mlii(signal)
    filt = bandpass(raw)

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for order, color in [(2, SERIES[1]), (4, SERIES[0])]:
        sos = butter(order, BAND, btype="bandpass", fs=FS, output="sos")
        w, h = sosfreqz(sos, worN=8192, fs=FS)
        # sosfiltfilt ileri-geri uygulandığı için etkin genlik yanıtı |H|²
        axes[0].plot(w, 20 * np.log10(np.abs(h) ** 2 + 1e-12), color=color,
                     label=f"{order}. derece (ileri-geri → etkin {2 * order}.)")
    axes[0].axvspan(*BAND, color=GRID, alpha=0.6, linewidth=0)
    axes[0].axvline(60, color=NEUTRAL, linestyle="--", linewidth=1)
    axes[0].text(61, -15, "60 Hz şebeke", fontsize=8, color=TEXT_2)
    axes[0].set(xscale="log", xlim=(0.05, 180), ylim=(-80, 5), xlabel="Frekans (Hz)",
                ylabel="Kazanç (dB)", title="Butterworth bant geçiren filtre yanıtı")
    axes[0].legend(loc="lower center", fontsize=8)

    for x, label, color in [(raw, "Ham", NEUTRAL), (filt, "Filtrelenmiş", SERIES[0])]:
        f, p = welch(x, fs=FS, nperseg=4096)
        axes[1].semilogy(f, p, color=color, label=label, linewidth=1)
    axes[1].set(xlim=(0, 100), ylim=(1e-9, None), xlabel="Frekans (Hz)",
                ylabel="Güç yoğunluğu (mV²/Hz)",
                title=f"Welch güç spektrumu – kayıt {record}")
    axes[1].legend(loc="upper right")
    savefig(fig, MODULE, "filter_response_psd")

    seg = slice(0, 20 * FS)
    t = np.arange(seg.stop) / FS
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4),
                             gridspec_kw={"height_ratios": [1, 1.2],
                                          "width_ratios": [1, 1, 0.035]})
    axes[0, 2].axis("off")
    for col, (x, label) in enumerate([(raw, "Ham"), (filt, "Bant geçiren (0,5–40 Hz)")]):
        axes[0, col].plot(t, x[seg], color=SERIES[0] if col else NEUTRAL, linewidth=0.7)
        axes[0, col].set(title=f"{label} – kayıt {record}, ilk 20 s", ylabel="mV",
                         xlim=(0, 20))
        f, tt, S = spectrogram(x[seg], fs=FS, window="hann", nperseg=256, noverlap=224)
        m = axes[1, col].pcolormesh(tt, f, 10 * np.log10(S + 1e-12), shading="auto",
                                    cmap="viridis", vmin=-80, vmax=-10)
        axes[1, col].set(ylim=(0, 80), xlim=(0, 20), xlabel="Zaman (s)",
                         ylabel="Frekans (Hz)", title=f"Spektrogram – {label[0].lower() + label[1:]}")
        axes[1, col].grid(False)
    fig.colorbar(m, cax=axes[1, 2], label="Güç (dB)")
    fig.text(0.5, -0.01, "STFT: Hann penceresi 256 örnek (0,71 s), %87,5 örtüşme",
             ha="center", fontsize=9, color=TEXT_2)
    savefig(fig, MODULE, "spectrogram_raw_vs_filtered")


def plot_class_templates(data) -> None:
    """DS1'de her sınıfın ortalama ± std atım şablonunu çizer."""
    t = (np.arange(-PRE, POST)) / FS * 1000
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, (c, name), color in zip(axes, enumerate(CLASSES), SERIES):
        b = data["beats"][data["y"] == c]
        mean, std = b.mean(0), b.std(0)
        ax.fill_between(t, mean - std, mean + std, color=color, alpha=0.2, linewidth=0)
        ax.plot(t, mean, color=color, linewidth=1.5)
        ax.set(title=f"{name} (n = {len(b):,})".replace(",", "."), xlabel="R'den zaman (ms)")
    axes[0].set_ylabel("mV (ort. ± std)")
    savefig(fig, MODULE, "class_templates_ds1")


# --------------------------------------------------------------------------- #
# 2. Filtre değerlendirmesi
# --------------------------------------------------------------------------- #
def filter_evaluation() -> None:
    """Filtre değerlendirmesini çalıştırır, ortalamaları tabloya yazar ve SNR grafiğini çizer."""
    res = denoise.evaluate_filters()
    res.to_csv(OUT / "filter_evaluation_raw.csv", index=False)
    agg = (res.groupby(["gürültü", "giriş SNR (dB)", "yöntem"], sort=False)
           [["çıkış SNR (dB)", "spektral yakınsama", "DTW (mV)"]].mean())
    save_table(agg, "filter_evaluation")

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    colors = dict(zip(denoise.METHODS, [NEUTRAL, SERIES[0], SERIES[1], SERIES[2]]))
    for ax, kind in zip(axes, denoise.NOISE_TYPES):
        sub = agg.loc[kind]
        for method in denoise.METHODS:
            vals = sub.xs(method, level="yöntem")["çıkış SNR (dB)"]
            ax.plot(vals.index, vals.values, "o-", color=colors[method], label=method,
                    linestyle="--" if method.startswith("Filtresiz") else "-")
        ceiling = agg.loc["Yok (yalnızca bozulma)"].xs(
            "Butterworth 0,5–40 Hz, 4. derece", level="yöntem")["çıkış SNR (dB)"].iloc[0]
        ax.axhline(ceiling, color=SERIES[0], linewidth=0.8, linestyle=":",
                   label="Butterworth 4. derece – gürültüsüz girişteki tavan")
        ax.set(title=kind, xlabel="Giriş SNR (dB)", xticks=denoise.INPUT_SNRS)
    axes[0].set_ylabel("Çıkış SNR (dB)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.16))
    fig.suptitle("Filtre başarımı: bilinen gürültü eklenmiş EKG (3 kayıt ortalaması)", y=1.03)
    savefig(fig, MODULE, "filter_snr")

    # Örnek: karışık gürültü, 6 dB
    rng = np.random.default_rng(SEED)
    ref, _ = denoise.clean_reference("100")
    noisy = denoise.add_noise(ref, "Karışık", 6, rng)
    seg = slice(0, 4 * FS)
    t = np.arange(seg.stop) / FS
    fig, axes = plt.subplots(4, 1, figsize=(11, 7), sharex=True, sharey=True)
    for ax, (label, x, color) in zip(axes, [
            ("Temiz referans", ref, TEXT), ("Gürültülü (karışık, 6 dB)", noisy, NEUTRAL),
            ("Butterworth 4. derece", bandpass(noisy), SERIES[0]),
            ("Dalgacık eşikleme", denoise.wavelet_denoise(noisy), SERIES[2])]):
        ax.plot(t, x[seg], color=color, linewidth=0.8)
        ax.text(0.005, 0.95, label, transform=ax.transAxes, fontsize=9, va="top",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.set_ylabel("mV")
    axes[-1].set_xlabel("Zaman (s)")
    axes[0].set_title("Kayıt 100: gürültü giderme örneği")
    savefig(fig, MODULE, "denoise_example")


# --------------------------------------------------------------------------- #
# 3–5. Sınıflandırma
# --------------------------------------------------------------------------- #
def class_metrics(y, pred) -> dict:
    """Makro/ağırlıklı F1, doğruluk ve S/V sınıfları için duyarlılık ile kesinliği hesaplar."""
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=range(4), zero_division=0)
    out = {"Makro F1": f1_score(y, pred, average="macro", labels=range(4), zero_division=0),
           "Ağırlıklı F1": f1_score(y, pred, average="weighted", zero_division=0),
           "Doğruluk": accuracy_score(y, pred)}
    for i, c in enumerate(CLASSES):
        out[f"F1 {c}"] = f[i]
    for c in ("S", "V"):
        i = CLASSES.index(c)
        out[f"Se {c} (duyarlılık)"] = r[i]
        out[f"+P {c} (kesinlik)"] = p[i]
    return out


def plot_confusions(y, preds: dict) -> None:
    """DS2 için satır normalize karışıklık matrislerini (parantezde adet) çizer."""
    fig, axes = plt.subplots(1, len(preds), figsize=(5 * len(preds), 4.4))
    for k, (ax, (name, pred)) in enumerate(zip(axes, preds.items())):
        cm = confusion_matrix(y, pred, labels=range(4))
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]:,})".replace(",", "."),
                        ha="center", va="center", fontsize=8.5,
                        color="white" if norm[i, j] > 0.6 else TEXT)
        ax.set(xticks=range(4), yticks=range(4), xticklabels=CLASSES, title=name,
               xlabel="Tahmin")
        ax.set_yticklabels(CLASSES if k == 0 else [])
        if k == 0:
            ax.set_ylabel("Gerçek")
        ax.grid(False)
    fig.suptitle("Karışıklık matrisleri – DS2 (satır normalize, parantezde adet)", y=1.02)
    savefig(fig, MODULE, "confusion_matrices")


def plot_training(history) -> None:
    """1D-CNN eğitim kaybı ile doğrulama makro F1 eğrisini çizer."""
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(h["epoch"], h["train_loss"], "o-", color=SERIES[0], label="Eğitim kaybı")
    ax2 = ax.twinx()
    ax2.plot(h["epoch"], h["val_macro_f1"], "o-", color=SERIES[1], label="Doğrulama makro F1")
    best = h["val_macro_f1"].idxmax()
    ax2.axvline(h.loc[best, "epoch"], color=NEUTRAL, linestyle=":")
    ax.set(xlabel="Epok", ylabel="Ağırlıklı çapraz entropi", title="1D-CNN eğitim eğrisi")
    ax2.set_ylabel("Makro F1 (doğrulama hastaları)")
    ax2.grid(False)
    lines = ax.get_lines()[:1] + ax2.get_lines()[:1]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper center",
              bbox_to_anchor=(0.5, -0.18), ncol=2)
    savefig(fig, MODULE, "cnn_training")


# --------------------------------------------------------------------------- #
# 6. Açıklanabilirlik
# --------------------------------------------------------------------------- #
def band_occlusion(rf, cnn, test) -> pd.DataFrame:
    """Her frekans bandı test atımlarından çıkarılınca makro F1 ne kadar düşüyor?"""
    def scores(beats, rr):
        """Verilen atımlarla iki modelin DS2 makro F1 skorunu döndürür (bant örtme için)."""
        X, _ = handcrafted(beats, rr)
        return {"Random Forest": f1_score(test["y"], rf.predict(X), average="macro"),
                "1D-CNN": f1_score(test["y"], cnn.predict(beats, rr), average="macro")}

    base = scores(test["beats"], test["rr"])
    rows = {}
    for lo, hi in OCCLUSION_BANDS:
        s = scores(band_stop(test["beats"], lo, hi), test["rr"])
        rows[f"{lo}–{hi} Hz"] = {m: base[m] - s[m] for m in base}
    rng = np.random.default_rng(SEED)
    rr_shuffled = test["rr"][rng.permutation(len(test["rr"]))]
    s = scores(test["beats"], rr_shuffled)
    rows["RR öznitelikleri (karıştırma)"] = {m: base[m] - s[m] for m in base}
    table = pd.DataFrame(rows).T
    table.index.name = "Çıkarılan bilgi"

    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(table))
    for i, (m, color) in enumerate(zip(table.columns, SERIES)):
        ax.bar(x + (i - 0.5) * 0.38, table[m], width=0.36, color=color, label=m)
    ax.set_xticks(x, table.index, rotation=20, ha="right")
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.axvline(len(OCCLUSION_BANDS) - 0.5, color=NEUTRAL, linestyle=":")
    ax.set(ylabel="Makro F1 düşüşü (DS2)",
           title="FFT bant örtme: hangi frekanslar sınıflandırma için gerekli?")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    savefig(fig, MODULE, "fft_band_importance")
    return table


def group_permutation(rf, X, y, names, n_repeats: int = 5) -> pd.DataFrame:
    """Öznitelik gruplarını birlikte karıştırma (ilişkili sütunlar tek tek
    karıştırılınca önem birbirine dağılır)."""
    groups = pd.Series(names).map(feature_group)
    base = f1_score(y, rf.predict(X), average="macro")
    rng = np.random.default_rng(SEED)
    rows = {}
    for g in groups.unique():
        cols = np.where(groups == g)[0]
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
            drops.append(base - f1_score(y, rf.predict(Xp), average="macro"))
        rows[g] = {"öznitelik sayısı": len(cols), "makro F1 düşüşü": np.mean(drops),
                   "std": np.std(drops)}
    table = pd.DataFrame(rows).T.sort_values("makro F1 düşüşü", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    t = table[::-1]
    ax.barh(t.index, t["makro F1 düşüşü"], xerr=t["std"], color=SERIES[0],
            error_kw={"ecolor": TEXT_2, "elinewidth": 1})
    ax.set(xlabel="Grup karıştırılınca makro F1 düşüşü (DS2, 5 tekrar)",
           title="Random Forest – öznitelik grubu önemi")
    ax.grid(axis="y", visible=False)
    savefig(fig, MODULE, "rf_group_importance")
    return table


def main() -> None:
    """M1 hattını uçtan uca çalıştırır: filtreler, DS1→DS2 modelleri, sızıntı gösterimi, XAI."""
    set_seed()
    torch.set_num_threads(4)
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    print("Filtre ve spektrum grafikleri…", flush=True)
    plot_filter_and_spectra()
    print("Filtre değerlendirmesi (SNR, spektral yakınsama, DTW)…", flush=True)
    filter_evaluation()

    train, test = load_beats(DS1), load_beats(DS2)
    counts = pd.DataFrame({"DS1 (eğitim)": np.bincount(train["y"], minlength=4),
                           "DS2 (test)": np.bincount(test["y"], minlength=4)}, index=CLASSES)
    counts.loc["Toplam"] = counts.sum()
    counts.loc["Kayıt sayısı"] = [len(DS1), len(DS2)]
    save_table(counts, "beat_counts", floatfmt=".0f")
    plot_class_templates(train)

    X_tr, names = handcrafted(train["beats"], train["rr"])
    X_te, _ = handcrafted(test["beats"], test["rr"])

    print("Random Forest ayarı (kayıt-gruplu 4 katlı CV)…", flush=True)
    rf_params, rf_results = tune_rf(X_tr, train["y"], train["record"], n_iter=8)
    save_table(pd.DataFrame(rf_results).sort_values("CV makro F1", ascending=False)
               .reset_index(drop=True).astype({"max_depth": str}), "rf_tuning")
    rf = make_rf(**rf_params).fit(X_tr, train["y"])

    print("1D-CNN eğitimi…", flush=True)
    fit_m, val_m, val_recs = patient_validation_split(train["record"], train["y"])
    cnn = CNNClassifier().fit(train["beats"][fit_m], train["rr"][fit_m], train["y"][fit_m],
                              (train["beats"][val_m], train["rr"][val_m], train["y"][val_m]))
    pd.DataFrame(cnn.history_).to_csv(OUT / "cnn_history.csv", index=False)
    plot_training(cnn.history_)

    preds = {"Random Forest": rf.predict(X_te), "1D-CNN": cnn.predict(test["beats"], test["rr"])}
    table = pd.DataFrame({m: class_metrics(test["y"], p) for m, p in preds.items()}).T

    print("Sızıntı gösterimi: rastgele atım bölmesi…", flush=True)
    X_all = np.vstack([X_tr, X_te])
    y_all = np.concatenate([train["y"], test["y"]])
    a_tr, a_te, b_tr, b_te = train_test_split(X_all, y_all, test_size=0.5, stratify=y_all,
                                              random_state=SEED)
    leaky = make_rf(**rf_params).fit(a_tr, b_tr)
    table.loc["RF – rastgele atım bölmesi (sızıntılı, yalnızca karşılaştırma)"] = \
        class_metrics(b_te, leaky.predict(a_te))
    save_table(table, "model_comparison")
    plot_confusions(test["y"], preds)

    print("Açıklanabilirlik: FFT bant örtme ve grup permütasyonu…", flush=True)
    save_table(band_occlusion(rf, cnn, test), "fft_band_importance")
    save_table(group_permutation(rf, X_te, test["y"], names), "rf_group_importance")
    top = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False).head(15)
    save_table(top.to_frame("Gini önemi (eğitim)"), "rf_top_features")

    (OUT / "settings.json").write_text(json.dumps({
        "rf_params": rf_params, "cnn_val_records": val_recs,
        "cnn_best_epoch": cnn.best_epoch_, "window": [PRE, POST], "band_hz": BAND},
        indent=2, default=str))
    print(f"Bitti: {time.time() - t0:.0f} sn. RF {rf_params}; "
          f"makro F1 RF {table.iloc[0, 0]:.3f}, CNN {table.iloc[1, 0]:.3f}")


if __name__ == "__main__":
    main()
