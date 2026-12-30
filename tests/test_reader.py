import cv2
import numpy as np
import pytest

import punchie
from cards import draw, place, punch

TEXT = "      PROGRAM HELLO  0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZ .<(+|$*);,%_>?:#@'=\"".ljust(80)
SPARSE = punch(TEXT)
DENSE = np.random.default_rng(1).random((12, 80)) < 0.5
BACKGROUNDS = {"dark": (45, 40, 38), "white": (255, 255, 255), "grey": (128, 128, 128),
               "wood": (90, 130, 170), "pale": (200, 200, 200), "cream": (180, 212, 228)}
DISTORTIONS = {
    "turned": dict(angle=7),
    "upside-down": dict(angle=184),
    "sideways": dict(angle=90, size=(1100, 1900)),
    "tilted": dict(tilt=0.3, angle=4, size=(2200, 1300)),
    "shadow": dict(shadow=0.6),
    "blur": dict(blur=3),
    "heavy-blur": dict(blur=5),
    "noise": dict(noise=15),
    "small": dict(scale=0.4, size=(1000, 700)),
    "everything": dict(angle=7, tilt=0.2, shadow=0.5, blur=1.5, noise=8, scale=0.8),
}


def photo(punches=SPARSE, background=BACKGROUNDS["dark"], cut=True, **options):
    return place(*draw(punches, background=background, cut=cut), background=background, **options)


def tagged_jpeg(image, orientation):
    """Return a JPEG file with an EXIF orientation."""
    ok, data = cv2.imencode(".jpg", image)
    assert ok
    tiff = (b"MM\0*\0\0\0\x08" + b"\0\x01" + b"\x01\x12\0\x03\0\0\0\x01\0"
            + bytes([orientation]) + b"\0\0" + b"\0\0\0\0")
    body = b"Exif\0\0" + tiff
    segment = b"\xff\xe1" + (len(body) + 2).to_bytes(2, "big") + body
    return data.tobytes()[:2] + segment + data.tobytes()[2:]


def wrong_columns(card, punches):
    return set(np.flatnonzero((card.punches != punches).any(axis=0)))


@pytest.mark.parametrize("punches", [SPARSE, DENSE, np.zeros((12, 80), bool)],
                         ids=["text", "dense", "empty"])
@pytest.mark.parametrize("background", ["dark", "white", "grey", "wood"])
def test_undistorted_cards_are_read_perfectly(punches, background):
    card = punchie.read(photo(punches, BACKGROUNDS[background]))
    assert np.array_equal(card.punches, punches)
    assert card.uncertain_columns == ()


@pytest.mark.parametrize("punches", [SPARSE, DENSE], ids=["text", "dense"])
@pytest.mark.parametrize("background", BACKGROUNDS)
@pytest.mark.parametrize("distortion", DISTORTIONS)
def test_errors_are_never_silent(punches, background, distortion):
    image = photo(punches, BACKGROUNDS[background], **DISTORTIONS[distortion])
    try:
        card = punchie.read(image)
    except punchie.CardNotFoundError:
        assert background in ("pale", "cream")  # refusing is only fair at low contrast
        return
    assert wrong_columns(card, punches) <= set(card.uncertain_columns)


@pytest.mark.parametrize("distortion", sorted(set(DISTORTIONS) - {"heavy-blur"}))
def test_moderate_distortion_is_read_perfectly(distortion):
    card = punchie.read(photo(**DISTORTIONS[distortion]))
    assert card.text == TEXT


def test_result_can_be_decoded_again_and_is_read_only():
    card = punchie.read(photo(punch("X = (A + B)", "ibm026")), encoding="ibm026")
    assert card.possible_encodings == ()
    assert card.text == "X = (A + B)".ljust(80)
    assert card.decode("ibm029") == "X # %A & B<".ljust(80)
    assert card.confidence.shape == (80,)
    with pytest.raises(ValueError):
        card.punches[0, 0] = True
    with pytest.raises(ValueError):
        card.confidence[0] = 1


def test_unknown_pattern_keeps_its_punches_and_confidence():
    punches = np.zeros((12, 80), bool)
    punches[3:6, 0] = True
    card = punchie.read(photo(punches))
    assert card.text[0] == "\ufffd"
    assert card.punches[3:6, 0].all()
    assert card.uncertain_columns == ()


def test_explicit_orientation_reads_a_card_without_a_cut():
    image = photo(cut=False)[::-1, ::-1].copy()
    assert punchie.read(image, orientation="rotated").text == TEXT


@pytest.mark.parametrize("reversed", [False, True])
@pytest.mark.parametrize("lean", [-30, -1, 0, 1, 30])
@pytest.mark.parametrize("top, turn, orientation", [
    ("top", 0, "normal"), ("left", 270, "normal"),
    ("bottom", 180, "rotated"), ("right", 90, "rotated")])
def test_orientation_is_the_side_of_the_image_that_the_top_is_nearest(
        top, turn, orientation, lean, reversed):
    image = photo(SPARSE[:, ::-1] if reversed else SPARSE, cut=False, size=(1900, 1900),
                  angle=turn + lean)  # clockwise
    card = punchie.read(image, orientation=orientation, reversed=reversed)
    assert np.array_equal(card.punches, SPARSE)


def test_card_without_a_cut_is_assumed_to_be_the_right_way_up():
    card = punchie.read(photo(cut=False))
    assert card.text == TEXT
    assert card.orientation == punchie.Orientation.NORMAL


@pytest.mark.parametrize("name, exif, turns", [
    ("NORMAL", 1, 0), ("ROTATE_270", 8, 1), ("ROTATE_180", 3, 2), ("ROTATE_90", 6, 3),
    ("MIRROR_HORIZONTAL", 2, 0), ("TRANSVERSE", 7, 1), ("MIRROR_VERTICAL", 4, 2),
    ("TRANSPOSE", 5, 3)])
def test_orientation_is_reported_as_in_exif(name, exif, turns, tmp_path):
    reversed = exif in (2, 4, 5, 7)
    image = photo(angle=8)
    image = np.rot90(image[:, ::-1] if reversed else image, -turns).copy()  # clockwise
    card = punchie.read(image, reversed=reversed)
    assert card.text == TEXT
    assert card.orientation is punchie.Orientation[name]
    assert card.orientation == exif
    # Tagged with that number, the image is turned upright by any EXIF reader.
    path = tmp_path / "tagged.jpg"
    path.write_bytes(tagged_jpeg(image, exif))
    upright = punchie.read(path, orientation="normal")
    assert upright.text == TEXT
    assert upright.orientation == 1


@pytest.mark.parametrize("rotated", [False, True])
def test_cut_at_the_top_right_does_not_mean_the_back(rotated):
    image = photo(SPARSE[:, ::-1])[:, ::-1]  # moves only the cut
    image = image[::-1, ::-1] if rotated else image
    assert punchie.read(image.copy()).text == TEXT


@pytest.mark.parametrize("rotated", [False, True])
def test_back_of_a_card_is_read_only_when_asked(rotated):
    image = photo()[:, ::-1]
    image = (image[::-1, ::-1] if rotated else image).copy()
    assert np.array_equal(punchie.read(image).punches, SPARSE[:, ::-1])
    assert punchie.read(image, reversed=True).text == TEXT


def test_greyscale_arrays_and_paths_are_accepted(tmp_path):
    image = photo()
    assert punchie.read(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)).text == TEXT
    path = tmp_path / "card.png"
    cv2.imwrite(str(path), image)
    assert punchie.read(path).text == TEXT
    assert punchie.read(str(path)).text == TEXT


@pytest.mark.parametrize("margin", [0, 8])
def test_transparent_surroundings_are_background(tmp_path, margin):
    punches = punch("CUT OUT 123")
    image, mask = draw(punches)
    image[mask == 0] = 255  # cut-outs often hide white behind transparent pixels
    image = np.dstack([image, mask])
    image = cv2.copyMakeBorder(image, *[margin] * 4, cv2.BORDER_CONSTANT,
                               value=(255, 255, 255, 0))
    path = tmp_path / "card.png"
    cv2.imwrite(str(path), image)
    card = punchie.read(path)
    np.testing.assert_array_equal(card.punches, punches)
    assert card.uncertain_columns == ()


def test_unreadable_files_are_reported(tmp_path):
    with pytest.raises(punchie.ImageLoadError):
        punchie.read(tmp_path / "missing.png")
    for content in (b"", b"not an image"):
        path = tmp_path / "bad.png"
        path.write_bytes(content)
        with pytest.raises(punchie.ImageLoadError):
            punchie.read(path)


@pytest.mark.parametrize("options", [
    dict(card_format="x"), dict(encoding="x"), dict(orientation="x")])
def test_bad_options_are_rejected(options):
    with pytest.raises(ValueError):
        punchie.read(photo(), **options)


@pytest.mark.parametrize("array", [
    np.zeros((10, 10, 4), np.uint8), np.zeros((10, 10), float), np.zeros((0, 0), np.uint8)])
def test_bad_arrays_are_rejected(array):
    with pytest.raises(ValueError):
        punchie.read(array)


def test_encoding_is_detected_by_default():
    card = punchie.read(photo(punch("X = (A + B)", "ibm026")))
    assert card.encoding == "ibm026"
    assert card.possible_encodings == ()
    assert card.text.rstrip() == "X = (A + B)"


def test_other_possible_encodings_are_reported():
    card = punchie.read(photo(punch("SMITH + SONS", "ibm026")))
    assert card.encoding == "ibm029"
    assert "ibm026" in card.possible_encodings


def test_binary_card_has_punches_but_no_text():
    punches = np.random.default_rng(0).random((12, 80)) < 0.3
    card = punchie.read(photo(punches))
    assert np.array_equal(card.punches, punches)
    assert card.encoding == "binary"
    assert card.possible_encodings == ()
    assert card.text is None
    assert len(card.decode("ibm029")) == 80


def test_encoding_can_be_forced_either_way():
    punches = np.random.default_rng(0).random((12, 80)) < 0.3
    assert len(punchie.read(photo(punches), encoding="ibm029").text) == 80
    assert punchie.read(photo(punch("HELLO")), encoding="binary").text is None
