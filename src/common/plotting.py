"""Tüm modüllerde ortak grafik stili ve kaydetme yardımcısı."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ekran olmadan dosyaya çizim
import matplotlib.pyplot as plt

from src.common.config import FIGURES

# Doğrulanmış kategorik palet; sabit sırayla atanır (renk modeli izler, sırayı değil).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
NEUTRAL = "#9c9c9c"

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelcolor": TEXT,
    "axes.edgecolor": NEUTRAL,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,  # ızgara çubukların arkasında kalsın
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "text.color": TEXT,
    "lines.linewidth": 2,
    "legend.frameon": False,
})


def savefig(fig, module: str, name: str) -> Path:
    """Grafiği outputs/figures/<modül>/<ad>.png olarak kaydeder ve kapatır."""
    out_dir = FIGURES / module
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path
