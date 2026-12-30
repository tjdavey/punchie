import numpy as np
import pytest

from cards import punch
from punchie import encodings
from punchie.encodings import UNKNOWN, decode, detect, get_table, pattern

ALPHANUMERIC = {
    **{digit: digit for digit in "0123456789"},
    **{f"12-{i}": c for i, c in enumerate("ABCDEFGHI", 1)},
    **{f"11-{i}": c for i, c in enumerate("JKLMNOPQR", 1)},
    **{f"0-{i}": c for i, c in enumerate("/STUVWXYZ", 1)},
}

EIGHTS = [f"{zone}8-{digit}" for zone in ("", "12-", "11-", "0-") for digit in range(2, 8)]
# Some sets put characters at 12-0 and 11-0, not at 12-8-2 and 11-8-2.
OVERPUNCHED = ["12-0" if h == "12-8-2" else "11-0" if h == "11-8-2" else h for h in EIGHTS]

# Rows copied from Jones: the character for a lone 12 punch, then the 24 characters
# after Z. A space means that no character is assigned.
JONES = {
    "ibm029": ("&", ":#@'=\"¢.<(+|!$*);¬ ,%_>?", EIGHTS),
    "ibm026": ("+", " ='    .)    $*    ,(   ", EIGHTS),
    "ibm026-commercial": ("&", " #@    .⌑    $*    ,%   ", EIGHTS),
    "ibm7040-report": ("&", "␢#@'>√?.⌑[<⯒!$*];Δ⧧,%˅\\⧻", OVERPUNCHED),
    "ibm7040-program": ("+", "␢=':>√?.)[<⯒!$*];Δ⧧,(˅\\⧻", OVERPUNCHED),
    "ibm1401": ("&", "␢#@:>√?.⌑(<⯒!$*);Δ⧧,%='\"", OVERPUNCHED),
}

# The 256 EBCDIC patterns in code order, three hex digits each, from SIMH's
# sim_card.c. This is independent of the FIPS 14 rules used by the library.
SIMH_EBCDIC = (
    "b0390188184182181180980580390388384382381380b807d03501481441421411409405"
    "40350348344342341340b40770330128124122121120920520330328324322321320b207"
    "f0310108104102101100900500310308304302301300b007000b01a81a41a21a11a09a05"
    "a0390288284282281280a806800d01c81c41c21c11c09c05c0350248244242241240a406"
    "400300681641621611609605603302c0024222221220a206e00f01e81e41e21e11e09e05"
    "e0310208204202201200a006b02b00a80a40a20a10a08a04a02a01a82a42a22a12a0aa06"
    "d02d00c80c40c20c10c08c04c02c01c82c42c22c12c0ac06702700680640620610608604"
    "60260168264262261260a606f02f00e80e40e20e10e08e04e02e01e82e42e22e12e0ae06"
    "a00900880840820810808804802801a83a43a23a13a0ba07600500480440420410408404"
    "402401c83c43c23c13c0bc0728270128024022021020820420220168364362361360b607"
    "200100080040020010008004002001e83e43e23e13e0be07"
)


def column(holes: str) -> np.ndarray:
    value = pattern(holes)
    return np.array([[value >> (11 - row) & 1] for row in range(12)], bool)


def test_pattern_puts_row_12_in_the_highest_bit():
    assert pattern("") == 0
    assert pattern("12") == 0x800
    assert pattern("9") == 0x001
    assert pattern("12-8-3") == 0x842


def test_every_encoding_is_listed():
    assert set(encodings.available()) == {*JONES, "ebcdic", "ascii"}


@pytest.mark.parametrize("name", JONES)
def test_every_entry_matches_the_published_row(name):
    top, tail, holes = JONES[name]
    assert len(tail) == 24
    expected = {pattern(h): c for h, c in ALPHANUMERIC.items()}
    expected |= {0: " ", pattern("12"): top, pattern("11"): "-"}
    expected |= {pattern(h): c for h, c in zip(holes, tail) if c != " "}
    assert get_table(name) == expected


def test_ebcdic_matches_simh():
    codes = [int(SIMH_EBCDIC[i:i + 3], 16) for i in range(0, 768, 3)]
    assert len(set(codes)) == 256
    assert get_table("ebcdic") == {
        holes: bytes([code]).decode("cp037") for code, holes in enumerate(codes)}


def test_ascii_has_128_distinct_patterns():
    table = get_table("ascii")
    assert sorted(table.values()) == [chr(code) for code in range(128)]


def test_ascii_agrees_with_ebcdic_except_where_the_standards_differ():
    ascii_table, ebcdic = get_table("ascii"), get_table("ebcdic")
    differing = {c for holes, c in ascii_table.items() if c.isprintable() and ebcdic[holes] != c}
    assert differing == set("![]^|")


@pytest.mark.parametrize("name", encodings.available())
def test_every_entry_is_one_character(name):
    assert all(len(character) == 1 for character in get_table(name).values())


def test_decode_reads_rows_from_12_down_to_9():
    punches = np.hstack([column(h) for h in ("12-8", "12-5", "11-3", "11-3", "11-6", "", "9")])
    assert decode(punches) == "HELLO 9"


def test_unassigned_pattern_becomes_replacement_character():
    assert decode(column("1-2-3")) == UNKNOWN


def test_tables_cannot_be_changed_by_callers():
    get_table("ibm029")[0] = "x"
    assert decode(column("")) == " "


def test_bad_arguments_are_rejected():
    with pytest.raises(ValueError, match="ibm029"):
        decode(column("1"), "nonsense")
    with pytest.raises(ValueError, match="shape"):
        decode(np.zeros((80, 12), bool))


@pytest.mark.parametrize("text, written, expected", [
    ("      IF (R1.NE.0.) X = Y + 2", "ibm029", ("ibm029",)),
    ("//STEP1 EXEC PROC=FORT,PARM='LIST,MAP'", "ibm029", ("ibm029",)),
    ("      X = (A + B) * C", "ibm026", ("ibm026",)),
    ("      CALL SUB(A,B)", "ibm026", ("ibm026",)),
])
def test_encoding_is_detected_from_the_symbols(text, written, expected):
    assert detect(punch(text, written)) == expected


def test_card_with_every_029_symbol_is_read_as_029():
    assert detect(punch(".<(+|$*);,%_>?:#@'=\""))[0] == "ibm029"


def test_whole_character_set_does_not_rule_out_an_encoding():
    # Every symbol appears once, so the unusual ones are no evidence.
    assert "ibm026-commercial" in detect(punch("&.⌑-$*/,%#@", "ibm026-commercial"))


def test_signed_zero_is_read_as_ebcdic():
    assert detect(punch("BALANCE 0012}", "ebcdic"))[0] == "ebcdic"


@pytest.mark.parametrize("text", ["", "HELLO WORLD 123", "A-B/C, D.E $5 *"])
def test_text_that_every_encoding_shares_is_not_ambiguous(text):
    assert detect(punch(text)) == ("ibm029",)


@pytest.mark.parametrize("text, written", [
    ("SMITH + SONS", "ibm026"),
    ("TOTAL = 5", "ibm026"),
    ("PART #12 ⌑", "ibm026-commercial"),
    ("      X = (A) * B", "ibm1401"),
])
def test_other_encodings_that_fit_are_listed(text, written):
    punches = punch(text, written)
    found = detect(punches)
    assert found[0] == "ibm029"
    assert decode(punches, written) in [decode(punches, name) for name in found[1:]]


def test_listed_encodings_all_give_different_text():
    punches = punch("SMITH & SONS #1")
    texts = [decode(punches, name) for name in detect(punches)]
    assert len(texts) > 1
    assert len(set(texts)) == len(texts)


def test_uncertain_columns_are_not_evidence():
    punches = punch("X = (A + B)", "ibm026")
    symbols = [2, 4, 7, 10]
    assert detect(punches, symbols) == ("ibm029",)


def test_binary_card_has_no_encoding():
    # EBCDIC defines 256 patterns, so it has a character for many of these.
    punches = np.random.default_rng(0).random((12, 80)) < 0.3
    assert detect(punches) == ("binary",)


def test_a_few_odd_columns_do_not_make_a_card_binary():
    punches = punch("NAME AND ADDRESS OF CUSTOMER")
    punches[[3, 4, 5, 6], [40, 41, 42, 43]] = True
    punches[7:, 40:44] = True
    assert detect(punches)[0] != "binary"


def test_card_with_one_odd_column_is_not_binary():
    punches = punch("")
    punches[9:, 0] = True  # 7-8-9, which ends a record on CDC computers
    assert detect(punches)[0] == "ibm029"
