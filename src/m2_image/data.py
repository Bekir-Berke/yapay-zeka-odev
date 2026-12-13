"""Modül 2 – Görüntü: MedMNIST v2 BloodMNIST (64x64).

Periferik kan yaymasından 17.092 hücre görüntüsü, 8 sınıf
(bazofil, eozinofil, eritroblast, olgunlaşmamış granülosit, lenfosit,
monosit, nötrofil, trombosit). Resmi train/val/test ayrımıyla gelir.
Kaynak: https://medmnist.com/  (Yang ve ark., Scientific Data, 2023)
"""
import numpy as np
from medmnist import INFO

from src.common.config import raw_dir

FLAG = "bloodmnist"
SIZE = 64  # 28, 64, 128, 224 seçenekleri var; transfer öğrenme için 64 yeterli ve hızlı.
DATA_DIR = raw_dir("m2_image")
FILE = DATA_DIR / f"{FLAG}_{SIZE}.npz"


def download() -> None:
    """BloodMNIST npz dosyasını indirir (yoksa)."""
    if FILE.exists():
        print(f"[m2] BloodMNIST zaten mevcut: {FILE}")
        return
    import medmnist

    DataClass = getattr(medmnist, INFO[FLAG]["python_class"])
    print(f"[m2] BloodMNIST ({SIZE}x{SIZE}) indiriliyor -> {DATA_DIR}")
    DataClass(split="train", download=True, size=SIZE, root=str(DATA_DIR))


def load() -> dict:
    """{'train_images', 'train_labels', 'val_...', 'test_...'} sözlüğünü döndürür."""
    with np.load(FILE) as npz:
        return {k: npz[k] for k in npz.files}


def class_names() -> list[str]:
    """BloodMNIST sınıf adlarını etiket sırasıyla döndürür."""
    labels = INFO[FLAG]["label"]
    return [labels[str(i)] for i in range(len(labels))]
