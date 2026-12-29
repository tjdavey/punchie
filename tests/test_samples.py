"""Check real scans and photos. See tests/samples/README.md."""

from pathlib import Path

import pytest

import punchie
from cards import punch
from punchie.encodings import UNKNOWN, decode
from punchie.rectify import ORIENTATIONS

SAMPLES = Path(__file__).parent / "samples"
IMAGES = sorted(p for p in SAMPLES.glob("*/*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"})

MOST_WRONG = 4  # columns, or 5% of a card

# Cards that Punchie cannot read yet. Remove an entry once its card passes.
TIGHT_CROP = "cropped so closely that the background colour is misjudged"
KNOWN_PROBLEMS = {
    "user_id_sample_00.normal.jpg": TIGHT_CROP,
    "general_purpose_sample_00.normal.jpg": "cropped closely; a wider border alone does not fix it",
    "jcl_sample_00.normal.jpg": TIGHT_CROP,
    "fortran_sample_00.jpg": "logo ink is as dark as the holes",
    "blank_sample_00.normal.jpg": TIGHT_CROP,
}


def sample_parameters():
    for path in IMAGES:
        reason = KNOWN_PROBLEMS.get(path.name)
        marks = [pytest.mark.xfail(reason=reason, strict=True)] if reason else []
        yield pytest.param(path, marks=marks, id=f"{path.parent.name}/{path.name}")


def orientation_of(path):
    """Return the orientation in a name such as deck-01.normal.jpg."""
    ending = Path(path.stem).suffix.removeprefix(".")
    return ending if ending in ORIENTATIONS else "auto"


def wrong_columns(punches, text, encoding):
    """Return the columns that differ from a transcription.

    U+FFFD in the text stands for any pattern that the encoding does not define.
    """
    text = text.ljust(80)
    differs = (punches != punch(text.replace(UNKNOWN, " "), encoding)).any(axis=0)
    decoded = decode(punches, encoding)
    return {i for i in range(80)
            if (decoded[i] != UNKNOWN if text[i] == UNKNOWN else differs[i])}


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


def test_replacement_character_means_a_pattern_outside_the_encoding():
    punches = punch("A7", "ibm026")
    punches[10, 1] = True  # 8-7, which the 026 does not define
    assert wrong_columns(punches, "A\ufffd", "ibm026") == set()
    assert wrong_columns(punches, "A7", "ibm026") == {1}
    assert wrong_columns(punch("AB", "ibm026"), "A\ufffd", "ibm026") == {1}


def test_orientation_is_taken_from_the_file_name():
    assert orientation_of(Path("deck-01.flipped-rotated.jpg")) == "flipped-rotated"
    assert orientation_of(Path("deck-01.jpg")) == "auto"
    assert orientation_of(Path("deck.01.jpg")) == "auto"


@pytest.mark.skipif(not IMAGES, reason="no real samples yet")
@pytest.mark.parametrize("path", list(sample_parameters()))
def test_real_card_is_read(path, record_property, capsys):
    encoding = path.parent.name
    card = punchie.read(path, encoding=encoding, orientation=orientation_of(path))
    uncertain = set(card.uncertain_columns)
    transcription = path.with_suffix(".txt")
    if not transcription.exists():
        with capsys.disabled():
            print(f"\n\n{path.name} ({encoding}): no transcription to compare")
            print(f"decoded  |{printable(card.text)}|")
        pytest.skip(f"{transcription.name} is missing")

    text = transcription.read_text("utf-8").rstrip("\r\n")
    wrong = wrong_columns(card.punches, text, encoding)
    silent = sorted(column + 1 for column in wrong - uncertain)
    record_property("wrong_columns", len(wrong))
    with capsys.disabled():  # show the comparison even when the test passes
        print(f"\n\n{path.name} ({encoding}): {80 - len(wrong)}/80 columns correct, "
              f"{len(uncertain)} uncertain, {len(silent)} wrong without warning")
        print(comparison(text, card.text, wrong, uncertain, card.aperture_columns))
        print("          ! wrong   x wrong but flagged   ? correct but flagged   # film")
    assert not silent, f"card columns wrong but not marked uncertain: {silent}"
    assert len(wrong) <= MOST_WRONG, f"{len(wrong)} columns are wrong"
