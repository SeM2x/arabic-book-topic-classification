"""Shared, stateless Arabic text preprocessing for every representation.

All functions are deterministic and fit no vocabulary or statistics. Any
data-dependent step (vectorizer vocabulary, IDF, Word2Vec weights) belongs
inside a cross-validation training fold.
"""

from __future__ import annotations

import re
import unicodedata

# Arabic diacritics (harakat), Quranic annotation marks, superscript alef,
# and the tatweel/kashida elongation character.
DIACRITICS_AND_TATWEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
# Keep only Arabic letters and whitespace; punctuation (including Arabic
# punctuation), Latin letters, digits (Arabic-Indic and Western) and symbols
# are converted to whitespace.
ARABIC_LETTERS_AND_SPACE = re.compile(r"[^\u0621-\u063A\u0641-\u064A\u0671-\u06D3\u06FA-\u06FF\s]")

# Conservative clitic-stripping constants (after normalisation).
_CONJUNCTIONS = ("و", "ف")
_PREPOSITIONS = ("ب", "ك", "ل")
_AL = "ال"
_MIN_REMAINING = 3          # conjunction / definite article
_MIN_REMAINING_PREP = 6     # single-letter preposition (e.g. ب + مكتبات)
_PREPOSITION_GUARD = {"لا", "لن", "لم", "لو", "لك", "لكن", "كي", "كما"}


def normalize_arabic(text: str) -> str:
    """Normalise Arabic orthography and remove non-Arabic noise.

    Steps: Unicode NFC, remove diacritics/tatweel, unify alef/hamza/ya/ta
    marbuta variants, remove punctuation/Latin/digits, collapse whitespace.
    Whitespace is preserved as single spaces so the result is safe for both
    word and character views.
    """
    if not isinstance(text, str):
        text = str(text or "")
    text = unicodedata.normalize("NFC", text)
    text = DIACRITICS_AND_TATWEEL.sub("", text)
    text = re.sub(r"[إأآٱ]", "ا", text)  # alef variants -> alef
    text = text.replace("ى", "ي")  # alef maqsura -> ya
    text = text.replace("ة", "ه")  # ta marbuta -> ha (documented choice)
    text = text.replace("ؤ", "و").replace("ئ", "ي")
    text = ARABIC_LETTERS_AND_SPACE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Normalise text and split it on whitespace into word tokens."""
    return normalize_arabic(text).split()


def strip_clitics(token: str) -> str:
    """Strip one conjunction, one preposition and one definite article.

    * A conjunction (و / ف) or the article ال is removed only when at least
      three Arabic letters remain.
    * A single-letter preposition (ب / ك / ل) is removed only when at least
      six letters remain, which avoids destroying lexical words such as
      كتاب, كلمات or برنامج while still normalising بالمكتبات -> مكتبات.
    * The fused ل + ال form (e.g. للمكتبات) is handled as one prefix.
    * Suffixes and stems are deliberately left untouched; character n-grams
      are responsible for suffix/root variation in the hybrid representation.
    """
    if not token:
        return token
    candidate = token

    if candidate[0] in _CONJUNCTIONS and len(candidate) - 1 >= _MIN_REMAINING:
        candidate = candidate[1:]

    if candidate.startswith("لل") and len(candidate) - 2 >= _MIN_REMAINING:
        candidate = candidate[2:]
    elif (
        candidate not in _PREPOSITION_GUARD
        and candidate[0] in _PREPOSITIONS
        and len(candidate) - 1 >= _MIN_REMAINING_PREP
    ):
        candidate = candidate[1:]

    if candidate.startswith(_AL) and len(candidate) - 2 >= _MIN_REMAINING:
        candidate = candidate[2:]

    return candidate or token


def preprocess_for_words(text: str) -> str:
    """Return the canonical word-view string: normalise + light clitic stripping."""
    tokens = normalize_arabic(text).split()
    return " ".join(strip_clitics(tok) for tok in tokens)


def preprocess_for_chars(text: str) -> str:
    """Return the canonical character-view string: normalise only (no stemming)."""
    return normalize_arabic(text)


def word_tokens(text: str) -> list[str]:
    """Tokenise using the canonical word view shared by all representations."""
    return preprocess_for_words(text).split()
