"""Check real scans and photos. See tests/samples/README.md."""

from pathlib import Path

import cv2
import numpy as np
import pytest

import punchie
from cards import draw, place, punch
from contact_sheet import BLUE, GREEN, RED, draw_tile, join_tiles
from punchie.encodings import UNKNOWN, decode
from punchie.rectify import ORIENTATIONS

SAMPLES = Path(__file__).parent / "samples"
COVERED = "\u2591"  # a column whose holes something hides in this photo


def find_images(samples):
    """Return images in <encoding>/ and, for many photos of one card, <encoding>/<card>/."""
    return sorted(p for pattern in ("*/*", "*/*/*") for p in samples.glob(pattern)
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"})


def encoding_of(path, samples):
    return path.relative_to(samples).parts[0]


def transcription_of(path, samples):
    """Return the text file for an image.

    Photos in a card's own folder share one, unless a photo has its own.
    """
    if path.parent.parent == samples or path.with_suffix(".txt").exists():
        return path.with_suffix(".txt")
    return path.parent / "card.txt"


IMAGES = find_images(SAMPLES)


def view_of(path):
    """Return the options in a name such as deck-01.rotated.reversed.jpg."""
    endings = path.stem.split(".")[1:]
    return {"orientation": next((e for e in endings if e in ORIENTATIONS), "auto"),
            "reversed": "reversed" in endings}


def punches_in(grid):
    """Return the punches in a grid as printed by `punchie --output punches`."""
    return np.array([[hole == "O" for hole in line[3:]] for line in grid.splitlines()])


def wrong_columns(punches, text, encoding, uncertain=()):
    """Return the columns that differ from a transcription.

    U+FFFD in the text stands for any pattern that the encoding does not define.
    COVERED stands for a column that nobody could read, which must be uncertain.
    """
    if encoding == "binary":
        return set(np.flatnonzero((punches != punches_in(text)).any(axis=0)))
    covered = {i for i, character in enumerate(text) if character == COVERED}
    text = text.replace(COVERED, " ")
    text = text.ljust(80)
    differs = (punches != punch(text.replace(UNKNOWN, " "), encoding)).any(axis=0)
    decoded = decode(punches, encoding)
    wrong = {i for i in range(80)
             if (decoded[i] != UNKNOWN if text[i] == UNKNOWN else differs[i])}
    return (wrong - covered) | (covered - set(uncertain))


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


def test_binary_transcription_is_a_grid_of_punches():
    grid = "\n".join(f"{label:>2} " + "O.".ljust(80, ".") for label in range(12))
    punches = np.zeros((12, 80), bool)
    punches[:, 0] = True
    assert wrong_columns(punches, grid, "binary") == set()
    punches[4, 7] = True
    assert wrong_columns(punches, grid, "binary") == {7}


def test_covered_columns_need_only_be_uncertain():
    text = COVERED * 2 + "CD"
    assert wrong_columns(punch("XYCD"), text, "ibm029", uncertain={0, 1}) == set()
    assert wrong_columns(punch("XYCD"), text, "ibm029", uncertain={0}) == {1}
    assert wrong_columns(punch("XYCE"), text, "ibm029", uncertain={0, 1, 3}) == {3}


def test_photos_in_a_card_folder_share_one_transcription(tmp_path):
    single = tmp_path / "ibm029" / "deck.jpg"
    photo = tmp_path / "ibm026" / "photo_sample_00" / "angled.JPG"
    for path in (single, photo):
        path.parent.mkdir(parents=True)
        path.touch()
    assert find_images(tmp_path) == [photo, single]
    assert encoding_of(photo, tmp_path) == "ibm026"
    assert transcription_of(photo, tmp_path) == photo.parent / "card.txt"
    assert transcription_of(single, tmp_path) == single.with_suffix(".txt")
    photo.with_suffix(".txt").touch()
    assert transcription_of(photo, tmp_path) == photo.with_suffix(".txt")


@pytest.mark.parametrize("name, orientation, reversed", [
    ("deck-01.jpg", "auto", False), ("deck.01.jpg", "auto", False),
    ("deck-01.rotated.jpg", "rotated", False), ("deck-01.reversed.jpg", "auto", True),
    ("deck-01.rotated.reversed.jpg", "rotated", True)])
def test_view_is_taken_from_the_file_name(name, orientation, reversed):
    assert view_of(Path(name)) == {"orientation": orientation, "reversed": reversed}


def test_contact_sheet_shows_matched_missed_and_extra_punches(tmp_path):
    path = tmp_path / "card.png"
    cv2.imwrite(str(path), place(*draw(punch("AB"))))
    card = punchie.read(path)

    def colours(expected):
        tile = draw_tile(path, {}, "card", "result", True, card=card,
                         expected=punch(expected))
        flattened = join_tiles([tile])[120:, 420:]
        return {name for name, colour in (("match", GREEN), ("missed", RED), ("extra", BLUE))
                if (flattened == colour).all(axis=-1).any()}

    assert colours("AB") == {"match"}
    assert colours("ABC") == {"match", "missed"}
    assert colours("A") == {"match", "extra"}


@pytest.mark.skipif(not IMAGES, reason="no real samples yet")
@pytest.mark.parametrize("path", IMAGES,
                         ids=lambda path: path.relative_to(SAMPLES).as_posix())
def test_real_card_is_read(path, record_property, capsys, save_tile):
    encoding = encoding_of(path, SAMPLES)
    name, view = path.relative_to(SAMPLES).as_posix(), view_of(path)
    try:
        card = punchie.read(path, **view)
    except punchie.PunchieError as error:
        if save_tile:
            save_tile(name, draw_tile(path, view, name, f"NOT READ: {error}", False))
        raise
    uncertain = set(card.uncertain_columns)
    if encoding == "binary":
        assert card.encoding == "binary"
        assert card.text is None
    decoded = card.decode(encoding) or ""
    transcription = transcription_of(path, SAMPLES)
    if not transcription.exists():
        with capsys.disabled():
            print(f"\n\n{path.relative_to(SAMPLES)} ({encoding}): no transcription to compare")
            print(f"decoded  |{printable(decoded)}|")
        if save_tile:
            save_tile(name, draw_tile(path, view, name, "no transcription", True, card=card))
        pytest.skip(f"{transcription.name} is missing")

    text = transcription.read_text("utf-8").rstrip("\r\n")
    wrong = wrong_columns(card.punches, text, encoding, uncertain)
    silent = sorted(column + 1 for column in wrong - uncertain)
    record_property("wrong_columns", len(wrong))
    if save_tile:
        result = (f"{80 - len(wrong)}/80 columns correct, {len(uncertain)} uncertain, "
                  f"{len(silent)} wrong without warning")
        known = "".join(" " if c in (COVERED, UNKNOWN) else c for c in text)
        save_tile(name, draw_tile(
            path, view, name, result, not wrong, card=card, wrong=wrong,
            expected=punches_in(text) if encoding == "binary" else punch(known, encoding),
            unchecked=[i for i, c in enumerate(text) if c in (COVERED, UNKNOWN)]))
    with capsys.disabled():  # show the comparison even when the test passes
        print(f"\n\n{path.relative_to(SAMPLES)} ({encoding}): {80 - len(wrong)}/80 columns correct, "
              f"{len(uncertain)} uncertain, {len(silent)} wrong without warning")
        if encoding == "binary":
            text = decoded = ""  # there is no text to compare, so show only the marks
        print(comparison(text, decoded, wrong, uncertain, card.aperture_columns))
        print("          ! wrong   x wrong but flagged   ? correct but flagged   # film")
    assert not wrong, f"wrong card columns: {sorted(column + 1 for column in wrong)}"

    if encoding == "binary":
        return

    def certain(name):
        return [c for i, c in enumerate(card.decode(name)) if i not in uncertain]

    names = (card.encoding, *card.possible_encodings)
    assert certain(encoding) in [certain(name) for name in names], f"detected as {names}"
