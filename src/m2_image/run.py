"""Modül 2 – Görüntü (BloodMNIST, 8 sınıflı kan hücresi sınıflandırma).

    python -m src.m2_image.run

Akış:
1. Veri özeti, sınıf dağılımı, örnek ve artırma görselleri.
2. Özel 2D-CNN (sıfırdan, 64 px) ve EfficientNet-B0 transfer öğrenme (128 px).
   Erken durdurma ve model seçimi yalnızca resmî doğrulama setiyle.
3. Test metrikleri: Top-1 / Top-5 doğruluk, makro ROC-AUC (bire-karşı-diğerleri),
   makro F1, log-kayıp; sınıf bazında F1; McNemar testi (iki modelin farkı).
   IoU/Dice uygulanamaz: BloodMNIST'te segmentasyon maskesi yok (sınıflandırma görevi).
4. Grad-CAM ısı haritaları ve sadakat testi: en yüksek Grad-CAM piksellerini
   silmek, aynı miktarda rastgele piksel silmekten daha çok mu düşürüyor?
"""
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import (confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support, roc_auc_score,
                             roc_curve, top_k_accuracy_score)

from src.common.config import OUTPUTS, SEED, TABLES, set_seed
from src.common.plotting import NEUTRAL, SERIES, TEXT, TEXT_2, savefig
from src.m2_image.data import class_names
from src.m2_image.models import (DEVICE, CustomCNN, GradCAM, TransferNet,
                                 predict_proba, train_model)
from src.m2_image.preprocess import (channel_stats, class_counts, load_splits,
                                     make_loaders, train_augmentation)

MODULE = "m2_image"
OUT = TABLES / MODULE
MODELS_DIR = OUTPUTS / "models" / MODULE
SHORT = ["bazofil", "eozinofil", "eritroblast", "olgunlaşmamış gran.", "lenfosit",
         "monosit", "nötrofil", "trombosit"]


def save_table(df: pd.DataFrame, name: str, floatfmt: str = ".4f") -> None:
    """Tabloyu hem CSV hem Markdown olarak modülün tablo klasörüne yazar."""
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv")
    (OUT / f"{name}.md").write_text(df.to_markdown(floatfmt=floatfmt))


def to_img(x: torch.Tensor) -> np.ndarray:
    """(3, H, W) tensörü çizim için (H, W, 3) diziye çevirir."""
    return x.permute(1, 2, 0).numpy()


# --------------------------------------------------------------------------- #
# 1. Veri görselleri
# --------------------------------------------------------------------------- #
def data_overview(splits) -> None:
    """Sınıf dağılımı tablosu, dağılım grafiği ve örnek/artırma görselleri üretir."""
    counts = pd.DataFrame(class_counts(splits), index=SHORT)
    counts.loc["Toplam"] = counts.sum()
    save_table(counts, "class_counts", floatfmt=".0f")

    fig, ax = plt.subplots(figsize=(9, 3.6))
    c = counts.drop("Toplam")["train"].sort_values()
    ax.barh(c.index, c.values, color=SERIES[0])
    for i, v in enumerate(c.values):
        ax.text(v + 30, i, f"{v:,}".replace(",", "."), va="center", fontsize=8.5, color=TEXT_2)
    ax.set(xlabel="Eğitim görüntüsü sayısı", title="BloodMNIST eğitim seti sınıf dağılımı")
    ax.grid(axis="y", visible=False)
    savefig(fig, MODULE, "class_distribution")

    x, y = splits["train"]
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(3, 8, figsize=(13, 5.4))
    for c in range(8):
        idx = rng.choice(np.where(y.numpy() == c)[0], 3, replace=False)
        for r, i in enumerate(idx):
            axes[r, c].imshow(to_img(x[i]))
            axes[r, c].axis("off")
        axes[0, c].set_title(SHORT[c], fontsize=9)
    fig.suptitle("Sınıf başına örnek görüntüler (64×64)", y=1.0)
    savefig(fig, MODULE, "samples")

    aug = train_augmentation()
    torch.manual_seed(SEED)
    fig, axes = plt.subplots(2, 6, figsize=(11, 4))
    for r, i in enumerate([0, 7]):
        axes[r, 0].imshow(to_img(x[i]))
        axes[r, 0].set_title("orijinal" if r == 0 else "", fontsize=9)
        for k in range(1, 6):
            axes[r, k].imshow(to_img(aug(x[i])))
            axes[r, k].set_title(f"artırma {k}" if r == 0 else "", fontsize=9)
        for a in axes[r]:
            a.axis("off")
    fig.suptitle("Eğitim artırmaları: kırpma, çevirme, 90° döndürme, renk oynaması", y=1.02)
    savefig(fig, MODULE, "augmentation_examples")


# --------------------------------------------------------------------------- #
# 3. Metrikler
# --------------------------------------------------------------------------- #
def metrics(y, p) -> dict:
    """Top-1/Top-5 doğruluk, makro ROC-AUC (OvR), makro F1 ve log-kayıp."""
    pred = p.argmax(1)
    return {"Top-1 doğruluk": top_k_accuracy_score(y, p, k=1, labels=range(8)),
            "Top-5 doğruluk": top_k_accuracy_score(y, p, k=5, labels=range(8)),
            "Makro ROC-AUC (OvR)": roc_auc_score(y, p, multi_class="ovr", average="macro"),
            "Makro F1": f1_score(y, pred, average="macro"),
            "Log-kayıp": log_loss(y, p, labels=range(8))}


def mcnemar(y, pa, pb) -> dict:
    """Aynı test görüntülerinde iki modelin hatalarını karşılaştıran kesin McNemar testi."""
    a_ok, b_ok = pa.argmax(1) == y, pb.argmax(1) == y
    b01, b10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    return {"yalnız özel CNN doğru": b01, "yalnız transfer doğru": b10, "p (kesin)": p}


def plot_confusions(y, probs: dict) -> None:
    """İki modelin test karışıklık matrislerini yan yana çizer."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for k, (ax, (name, p)) in enumerate(zip(axes, probs.items())):
        cm = confusion_matrix(y, p.argmax(1), labels=range(8))
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(8):
            for j in range(8):
                if cm[i, j]:
                    ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if norm[i, j] > 0.6 else TEXT)
        ax.set(xticks=range(8), yticks=range(8), title=name, xlabel="Tahmin")
        ax.set_xticklabels(SHORT, rotation=40, ha="right", fontsize=8.5)
        ax.set_yticklabels(SHORT if k == 0 else [], fontsize=8.5)
        if k == 0:
            ax.set_ylabel("Gerçek")
        ax.grid(False)
    fig.suptitle("Karışıklık matrisleri – test seti (satır normalize)", y=0.98)
    savefig(fig, MODULE, "confusion_matrices")


def plot_roc(y, p, name) -> None:
    """Sınıf başına ROC eğrilerini (bire-karşı-diğerleri) yakın plan ekseniyle çizer."""
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    colors = SERIES[:8]
    for c in range(8):
        fpr, tpr, _ = roc_curve(y == c, p[:, c])
        auc = roc_auc_score(y == c, p[:, c])
        ax.plot(fpr, tpr, color=colors[c], linewidth=1.3, label=f"{SHORT[c]} ({auc:.4f})")
    ax.plot([0, 1], [0, 1], color=NEUTRAL, linestyle="--", linewidth=0.8)
    ax.set(xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı",
           title=f"ROC eğrileri (bire-karşı-diğerleri) – {name}")
    # Eğriler sol üstte toplandığı için yakın plan ekseni
    ins = ax.inset_axes([0.42, 0.5, 0.55, 0.36])
    for c in range(8):
        fpr, tpr, _ = roc_curve(y == c, p[:, c])
        ins.plot(fpr, tpr, color=colors[c], linewidth=1.1)
    ins.set(xlim=(0, 0.1), ylim=(0.85, 1.0))
    ins.tick_params(labelsize=7)
    ax.legend(loc="lower right", fontsize=7.5, title="sınıf (AUC)", title_fontsize=8)
    savefig(fig, MODULE, "roc_curves_best")


def plot_training(histories: dict) -> None:
    """Kayıp ve doğrulama doğruluğu eğrilerini, seçilen epoku işaretleyerek çizer."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for (name, h), color in zip(histories.items(), SERIES):
        h = pd.DataFrame(h)
        axes[0].plot(h["epoch"], h["train_loss"], color=color, linestyle="--",
                     label=f"{name} – eğitim")
        axes[0].plot(h["epoch"], h["val_loss"], color=color, label=f"{name} – doğrulama")
        axes[1].plot(h["epoch"], h["val_acc"], "o-", color=color, markersize=3, label=name)
        best = h["val_acc"].idxmax()
        axes[1].plot(h.loc[best, "epoch"], h.loc[best, "val_acc"], "o", color=color,
                     markersize=9, markerfacecolor="none")
    axes[0].set(xlabel="Epok", ylabel="Çapraz entropi", title="Kayıp eğrileri")
    axes[1].set(xlabel="Epok", ylabel="Doğrulama doğruluğu",
                title="Doğrulama doğruluğu (halka = seçilen epok)")
    axes[0].legend(fontsize=8)
    axes[1].legend(loc="lower right")
    savefig(fig, MODULE, "training_curves")


# --------------------------------------------------------------------------- #
# 4. Grad-CAM
# --------------------------------------------------------------------------- #
def gradcam_grid(models: dict, x, y, probs: dict) -> None:
    """Her sınıftan iki model de doğru bildiyse bir örnek + iki modelin ayrıştığı örnekler."""
    cams = {n: GradCAM(m) for n, m in models.items()}
    names = list(models)
    pred = {n: p.argmax(1) for n, p in probs.items()}
    rng = np.random.default_rng(SEED)
    rows = []
    for c in range(8):
        ok = np.where((y == c) & (pred[names[0]] == c) & (pred[names[1]] == c))[0]
        rows.append(int(rng.choice(ok)))
    wrong = np.where(pred[names[1]] != y)[0]
    rows += [int(i) for i in rng.choice(wrong, 2, replace=False)]

    fig, axes = plt.subplots(len(rows), 3, figsize=(8, 2.3 * len(rows)))
    fig.subplots_adjust(top=0.955, hspace=0.32, wspace=0.08)
    for r, i in enumerate(rows):
        img = x[i:i + 1]
        axes[r, 0].imshow(to_img(img[0]))
        axes[r, 0].set_ylabel(f"gerçek: {SHORT[y[i]]}", fontsize=8)
        for k, n in enumerate(names):
            cam = cams[n](img)[0]
            axes[r, k + 1].imshow(to_img(img[0]))
            axes[r, k + 1].imshow(cam, cmap="jet", alpha=0.45)
            col = TEXT if pred[n][i] == y[i] else "#ec4647"
            axes[r, k + 1].set_xlabel(f"tahmin: {SHORT[pred[n][i]]}\n"
                                      f"(olasılık {probs[n][i].max():.2f})", fontsize=7.5,
                                      color=col)
        for a in axes[r]:
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
    axes[0, 0].set_title("Görüntü", fontsize=9)
    for k, n in enumerate(names):
        axes[0, k + 1].set_title(f"Grad-CAM\n{n}", fontsize=9)
    fig.suptitle("Grad-CAM: modeller nereye bakıyor?\n"
                 "(son iki satır: transfer modelinin hataları)", y=0.985, fontsize=10)
    savefig(fig, MODULE, "gradcam_grid")


def cam_faithfulness(models: dict, x, y, fractions=(0.1, 0.2, 0.3, 0.5)) -> pd.DataFrame:
    """Silme testi: Grad-CAM'in en önemli dediği pikseller görüntünün ortalama
    rengiyle doldurulur; aynı oranda rastgele piksel silmeyle karşılaştırılır.
    Grad-CAM sadıksa ilk durumda doğruluk çok daha fazla düşmelidir."""
    rows = []
    rng = torch.Generator().manual_seed(SEED)
    for name, model in models.items():
        cam_fn = GradCAM(model)
        cams = np.concatenate([cam_fn(x[i:i + 128]) for i in range(0, len(x), 128)])
        cams = torch.from_numpy(cams)
        fill = x.mean(dim=(2, 3), keepdim=True)
        for frac in (0.0,) + tuple(fractions):
            k = int(frac * 64 * 64)
            for mode in ("Grad-CAM en yüksek", "rastgele"):
                if k == 0 and mode == "rastgele":
                    continue
                if k == 0:
                    mask = torch.zeros(len(x), 64, 64, dtype=torch.bool)
                elif mode == "rastgele":
                    score = torch.rand(len(x), 64 * 64, generator=rng)
                    thr = score.topk(k, dim=1).values[:, -1:]
                    mask = (score >= thr).view(-1, 64, 64)
                else:
                    flat = cams.flatten(1)
                    thr = flat.topk(k, dim=1).values[:, -1:]
                    mask = (flat >= thr).view(-1, 64, 64)
                xm = torch.where(mask.unsqueeze(1), fill, x)
                with torch.no_grad():
                    model.eval()
                    pred = torch.cat([model(xm[i:i + 256].to(DEVICE)).argmax(1).cpu()
                                      for i in range(0, len(xm), 256)]).numpy()
                rows.append({"model": name, "silinen oran": frac, "yöntem": mode,
                             "doğruluk": float((pred == y).mean())})
    table = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, len(models), figsize=(11, 3.8), sharey=True)
    for ax, (name, color) in zip(axes, zip(models, SERIES)):
        sub = table[table["model"] == name]
        base = sub[sub["silinen oran"] == 0]["doğruluk"].iloc[0]
        for mode, ls in [("Grad-CAM en yüksek", "-"), ("rastgele", "--")]:
            s = sub[sub["yöntem"] == mode]
            xs = [0] + list(s["silinen oran"]) if mode == "rastgele" else list(s["silinen oran"])
            ys = [base] + list(s["doğruluk"]) if mode == "rastgele" else list(s["doğruluk"])
            ax.plot(np.array(xs) * 100, ys, "o-", linestyle=ls,
                    color=color if mode != "rastgele" else NEUTRAL, label=mode)
        ax.set(title=name, xlabel="Silinen piksel oranı (%)")
        ax.legend(loc="lower left")
    axes[0].set_ylabel("Test doğruluğu")
    fig.suptitle("Grad-CAM sadakat testi (piksel silme)", y=1.02)
    savefig(fig, MODULE, "gradcam_faithfulness")
    return table.pivot_table(index=["model", "silinen oran"], columns="yöntem",
                             values="doğruluk")


def main() -> None:
    """M2 hattını çalıştırır: veri özeti, iki modelin eğitimi, test metrikleri, Grad-CAM."""
    set_seed()
    t0 = time.time()
    splits = load_splits()
    data_overview(splits)
    train_loader, val_loader, test_loader = make_loaders(splits)
    mean, std = channel_stats(splits["train"][0])

    print(f"Özel CNN eğitimi ({DEVICE})…", flush=True)
    custom = CustomCNN(mean, std)
    h_custom = train_model(custom, train_loader, val_loader, epochs=30, lr=2e-3,
                           name="Özel CNN")
    print("Transfer öğrenme (EfficientNet-B0, ImageNet)…", flush=True)
    transfer = TransferNet(size=128)
    h_transfer = train_model(transfer, train_loader, val_loader, epochs=10, lr=1e-3,
                             name="EfficientNet-B0")
    # Ağırlıklar saklanır: grafikler yeniden eğitim yapmadan üretilebilir.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(custom.state_dict(), MODELS_DIR / "custom_cnn.pt")
    torch.save(transfer.state_dict(), MODELS_DIR / "efficientnet_b0.pt")
    for name, h in [("custom_cnn", h_custom), ("efficientnet_b0", h_transfer)]:
        pd.DataFrame(h).to_csv(OUT / f"history_{name}.csv", index=False)

    models = {"Özel CNN": custom, "EfficientNet-B0 (transfer)": transfer}
    histories = dict(zip(models, [h_custom, h_transfer]))
    plot_training(histories)

    probs, val_probs = {}, {}
    for name, m in models.items():
        probs[name], y_test = predict_proba(m, test_loader)
        val_probs[name], y_val = predict_proba(m, val_loader)
    table = pd.DataFrame({n: metrics(y_test, p) for n, p in probs.items()}).T
    table.insert(0, "Doğrulama doğruluğu", [metrics(y_val, val_probs[n])["Top-1 doğruluk"]
                                           for n in models])
    table["Parametre (M)"] = [sum(p.numel() for p in m.parameters()) / 1e6
                              for m in models.values()]
    table["Seçilen epok"] = [int(pd.DataFrame(h)["val_acc"].idxmax()) + 1
                             for h in histories.values()]
    save_table(table, "model_comparison")
    names = list(models)
    save_table(pd.DataFrame([mcnemar(y_test, probs[names[0]], probs[names[1]])]),
               "mcnemar_test")

    per_class = {}
    for n, p in probs.items():
        pr, rc, f1, sup = precision_recall_fscore_support(y_test, p.argmax(1), labels=range(8))
        per_class[(n, "Kesinlik")], per_class[(n, "Duyarlılık")] = pr, rc
        per_class[(n, "F1")] = f1
    pc = pd.DataFrame(per_class, index=SHORT)
    pc["Test adedi"] = sup
    save_table(pc, "per_class_metrics", floatfmt=".3f")
    plot_confusions(y_test, probs)
    best = table["Doğrulama doğruluğu"].idxmax()
    plot_roc(y_test, probs[best], best)

    print("Grad-CAM…", flush=True)
    x_test = splits["test"][0].float() / 255
    gradcam_grid(models, x_test, y_test, probs)
    save_table(cam_faithfulness(models, x_test, y_test), "gradcam_faithfulness")

    (OUT / "settings.json").write_text(json.dumps({
        "device": str(DEVICE), "custom_mean": mean, "custom_std": std,
        "transfer_input_size": 128, "best_by_val": best}, indent=2))
    print(f"Bitti: {time.time() - t0:.0f} sn. Test Top-1: "
          + ", ".join(f"{n} {table.loc[n, 'Top-1 doğruluk']:.4f}" for n in models))


if __name__ == "__main__":
    main()
