"""Proje genelinde kullanılan sabitler: klasör yolları ve rastgelelik tohumu."""
from pathlib import Path
import os
import random

import numpy as np

# Tekrarlanabilirlik için tek tohum. Tüm modüller bunu kullanır.
SEED = 42

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"


def raw_dir(module: str) -> Path:
    """Bir modülün ham veri klasörünü döndürür, yoksa oluşturur."""
    path = DATA_RAW / module
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int = SEED) -> None:
    """numpy, random ve (kuruluysa) torch için tohumu sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
