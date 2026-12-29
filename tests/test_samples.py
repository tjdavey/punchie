"""Check real scans and photos. See tests/samples/README.md."""

from pathlib import Path

import numpy as np
import pytest

import punchie
from cards import punch

SAMPLES = Path(__file__).parent / "samples"
IMAGES = sorted(p for p in SAMPLES.glob("*/*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"})


def printable(text):
    return "".join(c if c.isprintable() else "\ufffd" for c in text.ljust(80))


def comparison(expected, decoded, wrong, uncertain, aperture=()):
    """Line up both texts under a column ruler, with a marker for each problem."""
    ruler = "".join(f"{column:>10}" for column in range(10, 81, 10))
    marks = "".join(
        ("x" if column in uncertain else "!") if column in wrong
        else "?" if column in uncertain else "#" if column in aperture else " "
        for column in range(80))
    return "\n".join([
        f"          {ruler}",
        f"expected |{printable(expected)}|",
        f"decoded  |{printable(decoded)}|",
        f"          {marks.rstrip()}",
    ])


def test_comparison_marks_each_kind_of_difference():
    lines = comparison("ABCD", "AXCY", wrong={1, 3}, uncertain={2, 3},
                       aperture={4, 5}).splitlines()
    assert lines[1] == "expected |" + "ABCD".ljust(80) + "|"
    assert lines[2] == "decoded  |" + "AXCY".ljust(80) + "|"
    assert lines[3] == "          " + " !?x##"


@pytest.mark.skipif(not IMAGES, reason="no real samples yet")
@pytest.mark.parametrize("path", IMAGES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_real_card_has_no_silent_errors(path, record_property, capsys):
    encoding = path.parent.name
    card = punchie.read(path, encoding=encoding)
    uncertain = set(card.uncertain_columns)
    transcription = path.with_suffix(".txt")
    if not transcription.exists():
        with capsys.disabled():
            print(f"\n\n{path.name} ({encoding}): no transcription to compare")
            print(f"decoded  |{printable(card.text)}|")
        pytest.skip(f"{transcription.name} is missing")

    text = transcription.read_text("utf-8").rstrip("\r\n")
    expected = punch(text, encoding)
    wrong = {int(i) for i in np.flatnonzero((card.punches != expected).any(axis=0))}
    silent = sorted(column + 1 for column in wrong - uncertain)
    record_property("wrong_columns", len(wrong))
    with capsys.disabled():  # show the comparison even when the test passes
        print(f"\n\n{path.name} ({encoding}): {80 - len(wrong)}/80 columns correct, "
              f"{len(uncertain)} uncertain, {len(silent)} wrong without warning")
        print(comparison(text, card.text, wrong, uncertain, card.aperture_columns))
        print("          ! wrong   x wrong but flagged   ? correct but flagged   # film")
    assert not silent, f"card columns wrong but not marked uncertain: {silent}"
