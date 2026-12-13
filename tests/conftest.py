"""Ortak test yardımcıları: proje kökünü yola ekler, ham veri yoksa ilgili testi atlar."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import DATA_RAW  # noqa: E402


def require(*relative: str) -> None:
    """Gerekli ham veri dosyaları yoksa testi atlar (önce `python -m src.download_all`)."""
    missing = [r for r in relative if not (DATA_RAW / r).exists()]
    if missing:
        pytest.skip(f"ham veri yok: {', '.join(missing)}")
