import json
import subprocess
import sys

import cv2
import numpy as np
import pytest

from cards import draw, place, punch
from punchie.cli import main


@pytest.fixture
def card_path(tmp_path):
    path = tmp_path / "card.png"
    cv2.imwrite(str(path), place(*draw(punch("HELLO"))))
    return str(path)


def test_text_is_the_default(card_path, capsys):
    assert main([card_path]) == 0
    output = capsys.readouterr()
    assert output.out == "HELLO".ljust(80) + "\n"
    assert output.err == ""


def test_back_of_a_card_is_read_when_asked(tmp_path, capsys):
    path = str(tmp_path / "back.png")
    cv2.imwrite(path, place(*draw(punch("HELLO")))[:, ::-1])
    assert main([path, "--reversed"]) == 0
    assert capsys.readouterr().out == "HELLO".ljust(80) + "\n"


def test_card_without_a_cut_is_read_without_a_warning(tmp_path, capsys):
    path = str(tmp_path / "square.png")
    cv2.imwrite(path, place(*draw(punch("HELLO"), cut=False)))
    assert main([path]) == 0
    output = capsys.readouterr()
    assert output.out == "HELLO".ljust(80) + "\n"
    assert output.err == ""
    assert main([path, "--output", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["orientation"] == 1


def test_punches_are_drawn_as_a_grid(card_path, capsys):
    assert main([card_path, "--output", "punches"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 12
    assert lines[0] == "12 " + "OO".ljust(80, ".")
    assert lines[1] == "11 " + "..OOO".ljust(80, ".")


def test_json_has_the_whole_result(card_path, capsys):
    assert main([card_path, "--output", "json", "--encoding", "ibm026"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["image"] == card_path
    assert result["encoding"] == "ibm026"
    assert result["possible_encodings"] == []
    assert result["text"] == "HELLO".ljust(80)
    assert result["punches"][0] == "11".ljust(80, "0")
    assert len(result["confidence"]) == 80
    assert result["uncertain_columns"] == []


def test_failed_image_does_not_stop_the_others(card_path, tmp_path, capsys):
    assert main([str(tmp_path / "missing.png"), card_path]) == 1
    output = capsys.readouterr()
    assert output.out == "HELLO".ljust(80) + "\n"
    assert "missing.png" in output.err


def test_uncertain_columns_are_reported_as_card_columns(tmp_path, capsys):
    path = tmp_path / "low-contrast.png"
    cream = (180, 212, 228)  # nearly the same colour as the card
    cv2.imwrite(str(path), place(*draw(punch("A"), background=cream), background=cream))
    assert main([str(path)]) == 0
    assert "uncertain card columns: 1, 2, 3" in capsys.readouterr().err


def test_control_characters_are_not_printed(tmp_path, capsys):
    path = tmp_path / "control.png"
    cv2.imwrite(str(path), place(*draw(punch("A\x1bB", "ascii"))))
    assert main([str(path), "--encoding", "ascii"]) == 0
    assert capsys.readouterr().out == "A\ufffdB".ljust(80) + "\n"


def test_unknown_encoding_is_a_usage_error(card_path):
    with pytest.raises(SystemExit) as error:
        main([card_path, "--encoding", "nonsense"])
    assert error.value.code == 2


def test_module_can_be_run(card_path):
    result = subprocess.run([sys.executable, "-m", "punchie", card_path],
                            capture_output=True, text=True, check=True)
    assert result.stdout.startswith("HELLO")


def test_doubt_about_the_encoding_is_reported(tmp_path, capsys):
    path = str(tmp_path / "card.png")
    cv2.imwrite(path, place(*draw(punch("SMITH + SONS", "ibm026"))))
    assert main([path]) == 0
    output = capsys.readouterr()
    assert output.out.rstrip() == "SMITH & SONS"
    assert "read as ibm029, but could be ibm026" in output.err
    assert main([path, "--encoding", "ibm026"]) == 0
    output = capsys.readouterr()
    assert output.out.rstrip() == "SMITH + SONS"
    assert output.err == ""


def test_binary_card_is_shown_as_punches(tmp_path, capsys):
    path = str(tmp_path / "card.png")
    cv2.imwrite(path, place(*draw(np.random.default_rng(0).random((12, 80)) < 0.3)))
    assert main([path, "--output", "punches"]) == 0
    grid = capsys.readouterr().out
    assert main([path]) == 0
    output = capsys.readouterr()
    assert output.out == grid
    assert "binary card" in output.err
    assert main([path, "--output", "json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["encoding"] == "binary"
    assert result["text"] is None
