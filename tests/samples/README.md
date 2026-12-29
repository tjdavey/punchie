# Real card samples

Put each image in a folder named after its encoding, beside a text file with the
same name that holds the card's exact contents:

```
tests/samples/ibm029/fortran_sample_00.jpg
tests/samples/ibm029/fortran_sample_00.txt
```

If a card's corner cut is missing or not at the top left, put its orientation in
both names: `fortran_sample_00.normal.jpg` and `fortran_sample_00.normal.txt`.

Name files by the kind of card and a number, such as `payroll_sample_01`.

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

A card passes only if all 80 columns are right. A wrong column fails the test even
if Punchie marked it uncertain.

Without a text file, it prints only the decoded text and skips the check. Don't
use `-n` here, because it hides the comparison.

## Samples from the Punch Archive

These were reduced to at most 2,400 pixels wide, with transparent areas made black.

| Sample | Archive card |
|---|---|
| `ibm026/basic_sample_00` | 00253 |
| `ibm026/job_control_sample_00` | 00006 (punched) |
| `ibm029/aperture_sample_02` | 00072-a |
| `ibm029/aperture_sample_03` | 00323-a |
| `ibm029/blank_sample_00` | 00094 |
| `ibm029/fortran_sample_00` | 00067 |
| `ibm029/fortran_sample_01` | 00259-b |
| `ibm029/general_purpose_sample_00` | 00022 |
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
