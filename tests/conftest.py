import os
import shutil
import tempfile
from pathlib import Path

import cv2
import pytest

from contact_sheet import join_tiles

_FOLDER = "PUNCHIE_CONTACT_SHEET_TILES"  # also seen by pytest-xdist's workers


def _is_worker(config):
    return hasattr(config, "workerinput")


def pytest_addoption(parser):
    parser.addoption("--contact-sheet", metavar="FILE",
                     help="save an image of the card and punches found in every real sample")


def pytest_configure(config):
    sheet = config.getoption("--contact-sheet")
    if not sheet or _is_worker(config):
        return
    if Path(sheet).suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise pytest.UsageError("--contact-sheet must name a .png or .jpg file")
    os.environ[_FOLDER] = tempfile.mkdtemp(prefix="punchie-tiles-")


@pytest.fixture
def save_tile(request):
    """Return a function that adds a tile to the contact sheet, or None if not wanted."""
    if not request.config.getoption("--contact-sheet"):
        return None

    def save(name, tile):
        cv2.imwrite(str(Path(os.environ[_FOLDER]) / (name.replace("/", "__") + ".png")), tile)
    return save


def pytest_sessionfinish(session):
    config = session.config
    sheet = config.getoption("--contact-sheet")
    if not sheet or _is_worker(config):
        return
    folder = Path(os.environ.pop(_FOLDER))
    tiles = [cv2.imread(str(path)) for path in sorted(folder.glob("*.png"))]
    shutil.rmtree(folder)
    if tiles:
        path = Path(sheet).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), join_tiles(tiles)):
            raise OSError(f"cannot write {path}")
        config.stash[_SAVED] = f"contact sheet of {len(tiles)} samples: {path}"


_SAVED = pytest.StashKey[str]()


def pytest_terminal_summary(terminalreporter, config):
    if _SAVED in config.stash:
        terminalreporter.write_line(config.stash[_SAVED])
