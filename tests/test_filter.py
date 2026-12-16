import pytest
from filter_fineweb2 import check_doc, is_mt_farm, omrop_cap

FRISIAN = (
    "Hy hat it ek net dien, mar it is in moaie dei yn it doarp fan Fryslân "
    "en de bern binne noch bliid. "
) * 4
DUTCH = (
    "Het is een mooie dag en de kinderen zijn naar school gegaan, want het "
    "weer is goed voor een wandeling. "
) * 4


@pytest.mark.parametrize(
    ("url", "domain", "reason"),
    [
        ("https://fy.eturbonews.com/x", "fy.eturbonews.com", "blocklist"),
        ("https://fy.example.ru/x", "fy.example.ru", "fy.subdomain on .ru"),
        ("https://example.org/fy/news/123", "example.org", "mt_path_pattern"),
        ("https://example.org/FY/EN/page", "example.org", "mt_path_pattern"),
    ],
)
def test_is_mt_farm_positive(url, domain, reason):
    assert is_mt_farm(url, domain) == (True, reason)


@pytest.mark.parametrize(
    ("url", "domain"),
    [
        ("https://www.omropfryslan.nl/nijs/1", "www.omropfryslan.nl"),
        ("https://fy.wikipedia.org/wiki/Fryslân", "fy.wikipedia.org"),  # .org is not suspicious
        ("https://example.nl/fy/oer-ús", "example.nl"),  # /fy/ alone is fine
        ("", ""),
    ],
)
def test_is_mt_farm_negative(url, domain):
    assert is_mt_farm(url, domain) == (False, "")


def test_check_doc_routes_documents():
    assert check_doc({"url": "https://fy.example.com/a", "text": FRISIAN})[0] == "mt"
    assert check_doc({"url": "https://example.frl/a", "text": DUTCH})[0] == "quality"
    assert check_doc({"url": "https://omropfryslan.nl/a", "text": FRISIAN})[0] == "omrop"
    assert check_doc({"url": "https://example.frl/a", "text": FRISIAN})[0] == "keep"


def test_omrop_cap():
    # 25% cap with 300 others -> at most 100 Omrop docs (100 / 400 = 25%)
    assert omrop_cap(300, 1000, 25) == 100
    assert omrop_cap(300, 50, 25) == 50  # under the cap: keep all
    assert omrop_cap(0, 50, 25) == 0
    assert omrop_cap(10, 50, 100) == 50
