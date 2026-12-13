"""Tüm veri setlerini indirir.

Kullanım:
    python -m src.download_all            # hepsi
    python -m src.download_all m3 m4      # yalnızca seçilen modüller
"""
import sys

from src.m1_signal import data as m1
from src.m2_image import data as m2
from src.m3_classification import data as m3
from src.m4_regression import data as m4
from src.m5_timeseries import data as m5
from src.m6_panel import data as m6

MODULES = {"m1": m1, "m2": m2, "m3": m3, "m4": m4, "m5": m5, "m6": m6}


def main(selected: list[str]) -> None:
    """Seçilen modüllerin (boşsa hepsinin) veri setini indirir."""
    for key in selected or MODULES:
        MODULES[key].download()


if __name__ == "__main__":
    main(sys.argv[1:])
