# punchie

Read IBM 80-column punched cards from scans and photos.

```python
import punchie

card = punchie.read("card.jpg")
card.text                       # 80 characters, or None for a binary card
card.encoding                   # the detected encoding, such as "ibm029"
card.possible_encodings         # others that fit too but give different text, or ()
card.punches                    # (12, 80) bool array, row 12 first
card.confidence                 # 80 values from 0 to 1
card.uncertain_columns          # column indexes to check by eye, from 0
card.aperture_columns           # columns covered by microfilm, or ()
card.orientation                # how the card lay in the image, such as Orientation.NORMAL
card.decode(encoding="ibm026")  # decode again without the image
```

From the command line:

```bash
punchie card.jpg
punchie card.jpg --encoding ibm026 --output punches
punchie *.jpg --output json
```

Text and grids go to standard output. Warnings go to standard error and number
the columns from 1, as printed on the card. JSON numbers them from 0, like the
API. The exit status is 1 if any image could not be read.

## Encodings

Letters and digits are punched the same way in every encoding, but symbols are
not: one pattern is `%` on an IBM 029 keypunch and `(` on a 026. By default,
Punchie picks the encoding in which the symbols make most sense, and prefers
the commoner one, usually `ibm029`, if there is little to choose between them.
Any others that fit about as well are listed in `possible_encodings`, and the
command line prints a warning. If you know the encoding, pass `encoding` (or
`--encoding`), as a few symbols are often not enough to tell. The choices are in
`punchie.encodings.available()`.

A binary card, such as part of a compiled program, does not hold text. If many of
the punches make no sense in any encoding, `encoding` is `"binary"` and `text` is
`None`, and the command line prints the punches instead. Pass an encoding to
decode such a card anyway, or `binary` to treat any card this way.

## Aperture cards

Punchie detects the microfilm window of an aperture card. The columns it covers
are listed in `aperture_columns`, not `uncertain_columns`, and decode as blanks
unless there are punches above or below the window. Film that is nearly the same
colour as the card may not be detected.

## Images

### Taking a good image

- One card per image.
- High resolution scans of the whole card are best.
- Show the whole card, with some background on every side.
- Use a background that contrasts with the card. Dark and plain is best.
- If there are large logos or bold text on the card, use a background colour different from the card's printing (eg. avoid black backgrounds when large black logos are printed on cards)

## Orientation

### Input

Punchie automatically assumes cards are oriented front-facing and the correct way up in most scenarios. If the card 
has a corner cut, this is used to hint at the orientation, and it is assumed to be in one of the top corners of the card.

Where the orientation of the card cannot be determined by the card cut, or differs from the automatically determined
orientation you can override the orientation settings with the following configuration options.

| configuration key | cli flag | default | Description |
|---|---|---|---|
| `orientation` | `--orientation` | `auto` | `auto` uses the card cuts as hints or falls back to `normal` if none are found. `normal` for cards, where the top is oriented at the top of the image, 'rotated' if the top is oriented towards the bottom of the image. |
| `reversed` | `--reversed` | `false` | `true` for images of the reverse side of cards. |

Set `orientation` from the side of the image that the top edge of the card is nearest,
whether or not the card is reversed:

| Top of the card in the image | `orientation` |
|---|---|
| Top | `normal` |
| Left | `normal` |
| Bottom | `rotated` |
| Right | `rotated` |

### Output

`card.orientation`, and `orientation` in JSON, is how Punchie considered the card oriented
in the image when attempting to read it, as an EXIF orientation number. It is relative to the image after any
EXIF orientation of the image itself. Each constant is named after what turns the
image upright, with angles clockwise:

| Value | `punchie.Orientation` | Side shown |
|---|---|---|
| 1 | `NORMAL` | front |
| 2 | `MIRROR_HORIZONTAL` | back |
| 3 | `ROTATE_180` | front |
| 4 | `MIRROR_VERTICAL` | back |
| 5 | `TRANSPOSE` | back |
| 6 | `ROTATE_90` | front |
| 7 | `TRANSVERSE` | back |
| 8 | `ROTATE_270` | front |

A card at an angle gets the value for the nearest quarter turn.

## Development

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -n 4
```

To test real cards, see `tests/samples/README.md`.
