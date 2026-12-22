import pytest
from collect_opus_fy import MAX_CHARS, clean, filter_lines


def test_clean_collapses_whitespace():
    assert clean("  Ik bin\t hjir \n") == "Ik bin hjir"


def test_filter_lines_length_dedup_and_language(lid):
    seen: set[str] = set()
    lines = [
        "Ik bin hjir yn Ljouwert.",  # keep
        "  ik bin   hjir yn ljouwert. ",  # duplicate after cleaning/lowercasing
        "Ik ben hier in Leeuwarden.",  # Dutch -> fake LID says nl
        "kort",  # too short
        "Ik bin " + "x" * MAX_CHARS,  # too long
    ]
    assert list(filter_lines(lines, lid, 0.5, seen)) == ["Ik bin hjir yn Ljouwert."]
    # seen is shared across sources
    assert list(filter_lines(["Ik bin hjir yn Ljouwert."], lid, 0.5, seen)) == []


def test_collect_extra_filter_docs(lid):
    datasketch = pytest.importorskip("datasketch")
    from collect_extra_fy import LSH_THRESHOLD, MIN_CHARS, filter_docs

    from frisian_lm.common import MINHASH_PERM, make_minhash

    existing = "Dit is in tekst oer de skiednis fan Fryslân en de minsken dy't der wenje. " * 4
    new = "De keatsers binne op 'e fjilden fan it doarp drok dwaande mei it spul. " * 4
    lsh = datasketch.MinHashLSH(threshold=LSH_THRESHOLD, num_perm=MINHASH_PERM)
    lsh.insert("old-0", make_minhash(existing))
    rows = [
        {"text": existing},  # near-dup of the existing mix
        {"text": new},  # keep
        {"text": new},  # duplicate within new data
        {"text": "Ik bin hjir."},  # too short
        {"text": "Dit is een Nederlandse tekst. " * 10},  # not Frisian (fake LID)
    ]
    assert len(new.strip()) >= MIN_CHARS
    out = list(filter_docs(rows, "text", lid, lsh, 0.5, "t"))
    assert [t for t, _ in out if t] == [new.strip()]
    assert len(out) == len(rows)
