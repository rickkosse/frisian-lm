import json
import random

import pytest

datasketch = pytest.importorskip("datasketch")

from merge_and_split import split_ids  # noqa: E402
from merge_mix import (  # noqa: E402
    LSH_THRESHOLD,
    assemble_splits,
    dedup_new,
    index_existing,
    load_existing,
    with_meta,
)

from frisian_lm.common import MINHASH_PERM  # noqa: E402

DOC_A = "De Friese marren binne yn de simmer fol mei sylboaten en toeristen út it hiele lân. " * 3
DOC_B = "Ljouwert is de haadstêd fan de provinsje en hat in grut histoarysk sintrum. " * 3


def new_lsh():
    return datasketch.MinHashLSH(threshold=LSH_THRESHOLD, num_perm=MINHASH_PERM)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_with_meta_from_prefix_and_defaults():
    assert with_meta({"id": "wiki-1"}, None, None)["license"] == "CC-BY-SA-4.0"
    assert with_meta({"id": "fineweb-x"}, None, None)["source"] == "fineweb2"
    row = with_meta({"id": "bt-1", "url": "u"}, "bt-nl", "CC-BY-SA-4.0")
    assert row == {"id": "bt-1", "url": "u", "source": "bt-nl", "license": "CC-BY-SA-4.0"}
    # existing fields are never overwritten
    assert with_meta({"id": "wiki-1", "source": "own"}, "bt", None)["source"] == "own"


def test_load_existing_maps_split_aliases(tmp_path):
    write_jsonl(tmp_path / "train.jsonl", [{"text": "a"}])
    write_jsonl(tmp_path / "val.jsonl", [{"text": "b"}])
    write_jsonl(tmp_path / "test.jsonl", [{"text": "c"}])
    write_jsonl(tmp_path / "notes.jsonl", [{"text": "d"}])
    splits = load_existing(str(tmp_path))
    assert sorted(splits) == ["test", "train", "validation"]
    assert splits["validation"] == [{"text": "b"}]


def test_dedup_new_drops_exact_existing_and_near_dups():
    lsh = new_lsh()
    existing = {"train": [{"id": "wiki-1", "text": DOC_A}]}
    lines = index_existing(existing, lsh)
    rows = [
        {"text": DOC_A},  # exactly in existing mix
        {"text": DOC_B},  # new
        {"text": DOC_B},  # exact duplicate within new data
        {"text": DOC_B + " Ein."},  # near duplicate (one extra word)
        {"text": "te koart"},
    ]
    kept, stats = dedup_new(rows, lsh, lines, "bt-nl", "CC-BY-SA-4.0")
    assert [r["text"] for r in kept] == [DOC_B.strip()]
    assert kept[0]["source"] == "bt-nl"
    assert stats == {"raw": 5, "too_short": 1, "exact_dup": 1, "in_existing": 1, "near_dup": 1}


def test_assemble_splits_keeps_val_and_test():
    existing = {
        "train": [{"id": "wiki-1", "text": "t", "url": "u1"}],
        "validation": [{"id": "fineweb-2", "text": "v", "url": "u2"}],
        "test": [{"id": "wiki-3", "text": "x"}],
    }
    new = [{"id": f"bt-{i}", "text": str(i), "source": "bt-nl"} for i in range(5)]
    out = assemble_splits(existing, new, random.Random(0))
    assert len(out["train"]) == 6
    assert out["validation"] == [
        {"id": "fineweb-2", "text": "v", "url": "u2", "source": "fineweb2", "license": "ODC-BY-1.0"}
    ]
    assert [r["id"] for r in out["test"]] == ["wiki-3"]
    assert not any(r["id"].startswith("bt-") for r in out["validation"] + out["test"])


def test_assemble_splits_without_existing():
    new = [{"text": str(i)} for i in range(200)]
    out = assemble_splits({}, new, random.Random(0), 0.05, 0.05)
    assert (len(out["train"]), len(out["validation"]), len(out["test"])) == (180, 10, 10)


def test_split_ids_is_stratified():
    ids = {"fywiki": [f"w{i}" for i in range(100)], "fineweb2": [f"f{i}" for i in range(100)]}
    out = split_ids(ids, 0.9, 0.05, random.Random(0))
    assert len(out["train"]) == 180
    assert sum(i.startswith("w") for i in out["val"]) == 5
    assert sorted(out["train"] + out["val"] + out["test"]) == sorted(
        ids["fywiki"] + ids["fineweb2"]
    )
