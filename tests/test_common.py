import json

import pytest

from frisian_lm.common import (
    TOKENS_PER_CHAR,
    classify_frisian,
    est_tokens,
    is_quality_frisian,
    make_minhash,
    normalize,
    read_jsonl,
    shingles,
)

FRISIAN = " ".join(
    [
        "Hy hat it ek net dien, mar it is in moaie dei yn it doarp fan Fryslân "
        "en de bern binne noch bliid."
    ]
    * 3
)
DUTCH = " ".join(
    [
        "Het is een mooie dag en de kinderen zijn naar school gegaan, want het "
        "weer is goed voor een wandeling."
    ]
    * 3
)


def test_est_tokens():
    assert est_tokens(0) == 0
    assert est_tokens(1000) == int(1000 * TOKENS_PER_CHAR) == 340


def test_classify_frisian_and_dutch():
    assert classify_frisian(FRISIAN) == "clearly_frisian"
    assert classify_frisian(DUTCH) == "likely_dutch"
    assert classify_frisian("Te koart.") == "too_short"
    assert is_quality_frisian(FRISIAN)
    assert not is_quality_frisian(DUTCH)


def test_shared_words_do_not_count_as_dutch():
    # "dat", "die" and "je" are also Frisian and must not push a text to Dutch
    text = " ".join(["Dat die er doe, en je wisten it net yn it doarp fan ús."] * 4)
    assert classify_frisian(text) != "likely_dutch"


def test_normalize_and_shingles():
    assert normalize("  It   Is\nMoai ") == "it is moai"
    assert shingles("in twa trije", k=5) == {"in twa trije"}
    assert shingles("a b c d e f", k=5) == {"a b c d e", "b c d e f"}


def test_minhash_similarity():
    pytest.importorskip("datasketch")
    base = "de Alvestêdetocht is in reedriderstocht fan sawat 200 kilometer oer natoeriis lâns alve stêden"
    near = base + " yn Fryslân"
    other = "myn broer wennet yn Snits en wurket by in grut bedriuw yn de buert fan it stasjon"
    assert make_minhash(base).jaccard(make_minhash(near)) > 0.7
    assert make_minhash(base).jaccard(make_minhash(other)) < 0.3


def test_read_jsonl_skips_bad_lines(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text(
        json.dumps({"text": "a"}) + "\n\nnot json\n" + json.dumps({"text": "b"}) + "\n",
        encoding="utf-8",
    )
    assert [r["text"] for r in read_jsonl(p)] == ["a", "b"]


def test_langid_with_fake_model(lid):
    assert lid.fy("Ik wenje yn Ljouwert") > 0.9
    assert lid.nl("Ik woon in Leeuwarden") > 0.8
    assert lid.fy("Hoi", min_chars=10) == 0.0
