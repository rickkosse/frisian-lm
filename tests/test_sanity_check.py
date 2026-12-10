from sanity_check_fineweb2 import analyze_text, verdict


def test_analyze_text_flags_mojibake():
    assert analyze_text("Ã©n test")["has_mojibake"]
    assert not analyze_text("in moaie dei")["has_mojibake"]


def test_verdict_thresholds():
    assert verdict(90, 2).startswith("EXCELLENT")
    assert verdict(70, 10).startswith("GOOD")
    assert verdict(50, 30).startswith("MIXED")
    assert verdict(10, 80).startswith("PROBLEMATIC")
