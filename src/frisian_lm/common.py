"""
Shared helpers for the frisian-lm data, training and evaluation scripts.

- Language identification with fastText lid.176 (fy/nl probabilities)
- Word lists and a rule-based Frisian-vs-Dutch classifier
- JSONL reading
- MinHash near-duplicate helpers
- Token estimation (one method for every script)
- Stopping a RunPod pod after a job

Install from the repository root with ``pip install -e .`` and import with
``from frisian_lm.common import LangID, read_jsonl``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.request
from collections.abc import Iterator
from pathlib import Path

LID_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
DEFAULT_LID_PATH = Path("lid.176.bin")


# --------------------------------------------------------------- tokens ---

# One estimate for all scripts. Measured on the Frisian corpora (Wikipedia,
# FineWeb-2, back-translation) with the Gemma-3 tokenizer
# (unsloth/gemma-3-4b-it): 0.34 tokens per character, i.e. ~2.9 characters
# per token. Qwen3's tokenizer produces ~7% more. For exact counts use
# scripts/tools/count_tokens.py --tokenizer <hf-model-id>.
TOKENS_PER_CHAR = 0.34
TOKENIZER_NOTE = "estimate: 0.34 tokens/char, Gemma-3 tokenizer"


def est_tokens(chars: int) -> int:
    """Estimated number of tokens for a text of ``chars`` characters."""
    return int(chars * TOKENS_PER_CHAR)


# ---------------------------------------------------------- language ID ---


class LangID:
    """fastText lid.176 language identifier.

    Downloads the model if it is missing. Pass ``model`` to inject a
    pre-loaded (or fake) model, e.g. in tests.
    """

    def __init__(self, path: Path | str | None = None, model=None):
        if model is not None:
            self.model = model
            return
        import fasttext

        path = Path(path) if path else DEFAULT_LID_PATH
        if not path.exists():
            print(f"fastText model not found, downloading to {path} ...")
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(LID_URL, path)
        fasttext.FastText.eprint = lambda *a, **k: None  # silence a warning
        self.model = fasttext.load_model(str(path))

    def probs(self, text: str, k: int = 5) -> dict[str, float]:
        """Language code -> probability for the k most likely languages."""
        text = " ".join(text.split())[:1000]  # fastText wants a single line
        if not text:
            return {}
        # model.f.predict avoids the numpy-2 incompatibility in fasttext.predict()
        pairs = self.model.f.predict(text, k, 0.0, "strict")
        return {label.replace("__label__", ""): float(p) for p, label in pairs}

    def score(self, text: str, lang: str = "fy", min_chars: int = 0) -> float:
        if len(text.strip()) < min_chars:
            return 0.0
        return self.probs(text).get(lang, 0.0)

    def fy(self, text: str, min_chars: int = 0) -> float:
        return self.score(text, "fy", min_chars)

    def nl(self, text: str, min_chars: int = 0) -> float:
        return self.score(text, "nl", min_chars)


# ------------------------------------------- rule-based Frisian check ---

# Frequent Frisian function words. Matching is per word, so multi-word
# phrases cannot be used here.
FRISIAN_HIGH_SIGNAL = {
    "fan",
    "mei",
    "binne",
    "wurde",
    "wurdt",
    "yn",
    "ek",
    "net",
    "noch",
    "dat",
    "der",
    "hat",
    "hawwe",
    "is",
    "in",
    "de",
    "it",
    "fan't",
    "fan'e",
    "sa",
    "lykas",
}

# Dutch words that do not occur (in this form) in Frisian. Deliberately not
# listed: "dat", "die" and "je", which are also ordinary Frisian words.
DUTCH_ONLY = {
    "een",
    "het",
    "zijn",
    "worden",
    "wordt",
    "hebben",
    "geen",
    "ook",
    "naar",
    "voor",
    "deze",
    "we",
    "ze",
    "jij",
}

FRISIAN_CHARS = {"â", "û", "ô", "ê", "ú", "í", "ý"}

WORD_RE = re.compile(r"\b[a-zêûôâîáéúíóàùëïý']+\b")


def frisian_signals(text: str) -> dict:
    """Word-list based signals for one document."""
    words = WORD_RE.findall(text.lower())
    n = len(words)
    fy_hits = sum(1 for w in words if w in FRISIAN_HIGH_SIGNAL)
    nl_hits = sum(1 for w in words if w in DUTCH_ONLY)
    return {
        "n_chars": len(text),
        "n_words": n,
        "fy_marker_ratio": fy_hits / max(n, 1),
        "nl_only_ratio": nl_hits / max(n, 1),
        "fy_vs_nl_ratio": fy_hits / max(nl_hits, 1),
        "fy_char_density": sum(text.count(c) for c in FRISIAN_CHARS) / max(len(text), 1),
    }


def classify_frisian(text: str, min_words: int = 30) -> str:
    """Return too_short, clearly_frisian, likely_dutch, probably_frisian or unclear."""
    s = frisian_signals(text)
    if s["n_words"] < min_words:
        return "too_short"
    if s["fy_vs_nl_ratio"] > 3 and s["fy_marker_ratio"] > 0.02:
        return "clearly_frisian"
    if s["nl_only_ratio"] > s["fy_marker_ratio"] * 2:
        return "likely_dutch"
    if s["fy_marker_ratio"] > 0.01:
        return "probably_frisian"
    return "unclear"


def is_quality_frisian(text: str) -> bool:
    """True if a document is clearly or probably Frisian."""
    return classify_frisian(text) in ("clearly_frisian", "probably_frisian")


# ----------------------------------------------------------------- JSONL ---


def read_jsonl(path: Path | str) -> Iterator[dict]:
    """Read JSONL as UTF-8, skipping blank and malformed lines."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


# --------------------------------------------------------------- MinHash ---

MINHASH_PERM = 128


def normalize(text: str) -> str:
    """Lower-case and collapse whitespace."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def shingles(text: str, k: int = 5) -> set[str]:
    """Word k-grams of the normalized text (the whole text if it is shorter)."""
    words = normalize(text).split()
    if len(words) < k:
        return {normalize(text)}
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def make_minhash(text: str, num_perm: int = MINHASH_PERM, k: int = 5):
    """MinHash signature of the text's word shingles (requires datasketch)."""
    from datasketch import MinHash

    m = MinHash(num_perm=num_perm)
    for sh in shingles(text, k):
        m.update(sh.encode("utf-8"))
    return m


# ---------------------------------------------------------------- RunPod ---


def stop_runpod_pod() -> None:
    """Stop the current RunPod pod so it stops billing after a job."""
    pod_id = os.environ.get("RUNPOD_POD_ID")
    if not pod_id:
        print("No RUNPOD_POD_ID found; pod not stopped.")
        return
    if shutil.which("runpodctl") is None:
        print("runpodctl not found; pod not stopped. Stop it manually!")
        return
    print(f"Stopping pod {pod_id} ...")
    subprocess.run(["runpodctl", "stop", "pod", pod_id], check=False)
