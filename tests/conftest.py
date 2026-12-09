"""Shared test fixtures."""

import pytest

from frisian_lm.common import LangID


class FakeFastText:
    """Stand-in for a fastText model: 'fy' if the text has Frisian markers."""

    class _F:
        def predict(self, text, k, threshold, on_unicode_error):
            lowered = f" {text.lower()} "
            if any(w in lowered for w in (" yn ", " fan ", " binne ", " ik bin ")):
                return [(0.95, "__label__fy"), (0.04, "__label__nl")]
            return [(0.90, "__label__nl"), (0.05, "__label__fy")]

    f = _F()


@pytest.fixture
def lid():
    return LangID(model=FakeFastText())
