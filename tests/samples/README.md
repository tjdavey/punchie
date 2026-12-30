# Real card samples

Put each image in a folder named after its encoding, beside a text file with the
same name that holds the card's exact contents:

```
tests/samples/ibm029/fortran_sample_00.jpg
tests/samples/ibm029/fortran_sample_00.txt
```

If a card's corner cut is missing, hidden or not on the top edge, put its orientation,
`normal` or `rotated` (see the main README), in both names: `fortran_sample_00.normal.jpg` and
`fortran_sample_00.normal.txt`. If the image shows the back of the card, end the name
with `.reversed` in the same way.

Put binary cards, which do not hold text, in `binary/`. Their text file holds the
punches as `punchie --output punches` prints them: 12 lines, from row 12 to row 9,
each with a two-character label, a space and 80 columns of `O` or `.`.

Name files by the kind of card and a number, such as `payroll_sample_01`.

## Many photos of one card

Give the card its own folder, with one `card.txt` that all its photos share:

```
tests/samples/ibm029/photo_sample_00/card.txt
tests/samples/ibm029/photo_sample_00/flat_daylight.jpg
tests/samples/ibm029/photo_sample_00/tilted_30_lamp.jpg
tests/samples/ibm029/photo_sample_00/upside_down_shadow.jpg
```

Name each photo after its angle and conditions. Corners of the card, or one
whole end, may be covered or out of the picture. If that hides holes, give the photo its own text
file with the same name as the photo, and put `░` (U+2591) for each column that
cannot be read in full. Punchie passes only if it marks those columns uncertain.

Save photos as JPEG, PNG or TIFF; iPhone HEIC files are
not picked up. Remove location data before committing photos.

## Transcribing and testing

Transcribe the punches by eye, not from Punchie's own output. The first character
is card column 1, so keep any leading blanks. Trailing blanks may be left out.
Use `�` (U+FFFD) for a punch that has no character in the card's encoding.
Include flat scans and handheld photos, then run:

```bash
.venv/bin/pytest tests/test_samples.py
```

For each card, this prints the transcription above the decoded text, with a mark
under each problem column:

- `!` wrong, with no warning
- `x` wrong, but marked uncertain
- `?` correct, but marked uncertain
- `#` covered by the film of an aperture card; leave these columns blank in the
  text file

A card passes only if all 80 columns are right, apart from any marked `░`. A wrong column fails the test even
if Punchie marked it uncertain.

Without a text file, it prints only the decoded text and skips the check. Don't
use `-n` here, because it hides the comparison.

## Contact sheet

To check the results by eye, save them all as one image:

```bash
.venv/bin/pytest tests/test_samples.py -n 4 --contact-sheet=contact-sheet.png
```

Add `-k photo_sample_01`, for example, to include only some samples. Each tile shows
the photo with the outline found in green and any hidden parts shaded red. Beside it
is the flattened card with a box around each punch: green if it matches the
transcription, red if it was missed, blue if it should not be there, and grey if it
is not checked. Above the columns, yellow means uncertain and red means wrong.

## Samples from the Punch Archive

These were reduced to at most 2,400 pixels wide, with transparent areas made black.

| Sample | Archive card |
|---|---|
| `binary/general_purpose_sample_00` | 00206-b |
| `binary/ibm704_sample_00` | 00257-b |
| `binary/scope_sample_00` | 00026-a |
| `ibm026/basic_sample_00` | 00253 |
| `ibm026/fortran_sample_00` | 00096 |
| `ibm026/job_control_sample_00` | 00006 (punched) |
| `ibm026-commercial/test_pattern_sample_00` | 00309 |
| `ibm029/aperture_sample_02` | 00072-a |
| `ibm029/aperture_sample_03` | 00323-a |
| `ibm029/blank_sample_00` | 00094 |
| `ibm029/fortran_sample_00` | 00067 |
| `ibm029/fortran_sample_01` | 00259-b |
| `ibm029/general_purpose_sample_00` | 00022 |
| `ibm029/general_purpose_sample_01` | 00132-a |
| `ibm029/jcl_sample_00` | 00066-a |
| `ibm029/payroll_sample_00` | 00190-a |
| `ibm029/payroll_sample_01` | 00190-b |
| `ibm029/purchase_order_sample_00` | 00142-a |
| `ibm029/test_pattern_sample_00` | 00278 |
| `ibm029/user_id_sample_00` | 00009 |
| `ibm029/visitor_sample_00` | 00305 |

`fortran_sample_00_green` is a copy of `fortran_sample_00` with the surroundings and
holes recoloured, as if the card lay on green paper. It is not a separate scan.

In `basic_sample_00`, columns 9 and 49 are punched 8-7, which the 026 does not
define. The keypunch overprinted a 7 and an 8 there, so the punches were made by
hand. The author probably meant them as quotation marks.

`general_purpose_sample_01` has no printing, so its encoding is a guess. Only column
15 depends on it: `<` in `ibm029`, `)` in `ibm026` or `⌑` in `ibm026-commercial`.
