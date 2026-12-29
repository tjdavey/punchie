"""Check real scans and photos. See tests/samples/README.md."""

from pathlib import Path

import numpy as np
import pytest

import punchie
from cards import punch

SAMPLES = Path(__file__).parent / "samples"
IMAGES = sorted(p for p in SAMPLES.glob("*/*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"})


@pytest.mark.skipif(not IMAGES, reason="no real samples yet")
@pytest.mark.parametrize("path", IMAGES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_real_card_has_no_silent_errors(path, record_property):
    encoding = path.parent.name
    expected = punch(path.with_suffix(".txt").read_text("utf-8").rstrip("\r\n"), encoding)
    card = punchie.read(path, encoding=encoding)
    wrong = set(np.flatnonzero((card.punches != expected).any(axis=0)))
    record_property("wrong_columns", len(wrong))
    print(f"\n{path.name}: {80 - len(wrong)}/80 columns correct, "
          f"{len(card.uncertain_columns)} uncertain")
    assert wrong <= set(card.uncertain_columns)
