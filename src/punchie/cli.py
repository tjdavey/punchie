"""Command-line interface."""

import argparse
import json
import sys
from collections.abc import Sequence

from . import encodings
from .errors import PunchieError
from .reader import Card, read
from .rectify import ORIENTATIONS

_ENCODINGS = ("auto", *encodings.available(), encodings.BINARY)
_ROW_LABELS = ("12", "11", *"0123456789")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the tool. Return 0 if every image was read, or 1 if any failed."""
    parser = argparse.ArgumentParser(
        prog="punchie", description="Read IBM 80-column punched cards from images.")
    parser.add_argument("images", nargs="+", metavar="IMAGE", help="image of a single card")
    parser.add_argument("-e", "--encoding", default="auto",
                        choices=_ENCODINGS,
                        metavar="NAME", help="character encoding (default: %(default)s); one of: "
                        + ", ".join(_ENCODINGS))
    parser.add_argument("-r", "--orientation", default="auto", choices=ORIENTATIONS,
                        help="which way up the card is; auto uses its corner cut "
                        "(default: %(default)s)")
    parser.add_argument("--reversed", action="store_true", help="the image shows the back")
    parser.add_argument("-o", "--output", default="text", choices=("text", "punches", "json"),
                        help="what to print (default: %(default)s)")
    args = parser.parse_args(argv)

    status = 0
    for path in args.images:
        try:
            card = read(path, encoding=args.encoding, orientation=args.orientation,
                        reversed=args.reversed)
        except PunchieError as error:
            print(f"punchie: {path}: {error}", file=sys.stderr)
            status = 1
            continue
        if args.output == "json":
            print(_json(path, card))
            continue
        as_text = args.output == "text" and card.text is not None
        print(_printable(card.text) if as_text else _grid(card))
        if args.output == "text" and not as_text:
            print(f"punchie: {path}: binary card, so showing its punches", file=sys.stderr)
        if card.possible_encodings and args.output == "text":
            print(f"punchie: {path}: read as {card.encoding}, but could be "
                  f"{' or '.join(card.possible_encodings)}", file=sys.stderr)
        if card.aperture_columns:
            first, last = card.aperture_columns[0] + 1, card.aperture_columns[-1] + 1
            print(f"punchie: {path}: aperture card: film covers card columns {first} to {last}",
                  file=sys.stderr)
        if card.uncertain_columns:
            columns = ", ".join(str(index + 1) for index in card.uncertain_columns)
            print(f"punchie: {path}: uncertain card columns: {columns}", file=sys.stderr)
    return status


def _printable(text: str) -> str:
    """Hide control characters, which could otherwise disturb the terminal."""
    return "".join(c if c.isprintable() else encodings.UNKNOWN for c in text)


def _grid(card: Card) -> str:
    return "\n".join(
        f"{label:>2} " + "".join("O" if hole else "." for hole in row)
        for label, row in zip(_ROW_LABELS, card.punches))


def _json(path: str, card: Card) -> str:
    """Return one line of JSON. Column indexes start at 0, as in the API."""
    return json.dumps({
        "image": path,
        "encoding": card.encoding,
        "possible_encodings": list(card.possible_encodings),
        "text": card.text,
        "punches": ["".join("1" if hole else "0" for hole in row) for row in card.punches],
        "confidence": [round(float(value), 3) for value in card.confidence],
        "uncertain_columns": list(card.uncertain_columns),
        "aperture_columns": list(card.aperture_columns),
        "orientation": card.orientation,
    })
