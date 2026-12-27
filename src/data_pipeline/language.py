"""Conservative script and vocabulary hints; no pretrained language model.

These heuristics catch common mixed-script and cue-word cases, not every code
switch or short utterance. A single lexical cue is deliberately insufficient
for confident English/French classification. Detected mixtures should be
reviewed rather than assigned to a training split.
"""

import re
import math
from typing import Callable


ARABIC_RANGE = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")
LATIN_WORD = re.compile(r"[a-zà-ÿœ]+", re.IGNORECASE)
FRENCH_CUES = frozenset({
    "bonjour", "merci", "avec", "dans", "pour", "une", "des", "est", "sont",
    "vous", "nous", "français", "française", "chien", "tout", "monde", "beaucoup",
    "comment", "mais", "qui", "que", "pas", "je", "tu", "elle", "il", "sur",
    "mon", "ma", "mes", "votre", "aux", "du", "au", "et", "les",
})
ENGLISH_CUES = frozenset({
    "hello", "thanks", "with", "from", "the", "and", "this", "that", "are",
    "you", "we", "english", "world", "good", "morning", "love", "house",
    "cat", "dog", "my", "is", "was", "have", "has", "not", "but", "they",
    "their", "what", "where", "when", "how", "welcome", "please", "hi",
})
SHORT_CUES = frozenset({"hi"})
FRENCH_DIACRITICS = set("àâæçéèêëîïôœùûüÿ")


def _latin_evidence(text: str) -> tuple[set[str], set[str]]:
    """Return language cues and distinct cue words found in Latin-script text."""
    words = [word.casefold() for word in LATIN_WORD.findall(text)]
    english = {word for word in words if word in ENGLISH_CUES}
    french = {word for word in words if word in FRENCH_CUES}
    # Very short tokens such as “hi” are only useful as mixture evidence when
    # a separate, longer cue supports another language in the same text.
    long_english = {word for word in english if len(word) >= 3}
    long_french = {word for word in french if len(word) >= 3}
    if english & SHORT_CUES and long_french:
        long_english.update(english & SHORT_CUES)
    if french & SHORT_CUES and long_english:
        long_french.update(french & SHORT_CUES)
    return long_english, long_french


def detect_language(text: str) -> tuple[str, float]:
    """Return a conservative (language, confidence) heuristic, or ('und', 0)."""
    if not text or not text.strip():
        return "und", 0.0
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return "und", 0.0
    arabic_count = sum(bool(ARABIC_RANGE.fullmatch(char)) for char in letters)
    if arabic_count / len(letters) >= 0.5:
        return "ar", arabic_count / len(letters)

    english_words, french_words = _latin_evidence(text)
    if not english_words and not french_words:
        return "und", 0.0
    french_score = len(french_words)
    english_score = len(english_words)
    if french_score > english_score:
        confidence = 0.50 if french_score == 1 else min(0.95, 0.55 + 0.1 * french_score)
        return "fr", confidence
    if english_score > french_score:
        confidence = 0.50 if english_score == 1 else min(0.95, 0.55 + 0.1 * english_score)
        return "en", confidence
    return "und", 0.0


def detect_mixed_languages(text: str) -> tuple[str, ...]:
    """Return multiple languages only when each has observable text evidence.

    Arabic/Latin mixing requires at least three letters and at least 15% of
    letters from each script. Latin-language mixing requires a distinct cue
    word from each language; a short cue such as “hi” counts only alongside a
    longer cue for the other language. Unknown Latin evidence alongside Arabic
    is represented by ``und`` so the pipeline still routes it to review.
    This does not detect every code-switch.
    """
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return ()
    found: set[str] = set()
    arabic_count = sum(bool(ARABIC_RANGE.fullmatch(char)) for char in letters)
    latin_count = len(letters) - arabic_count
    arabic_share = arabic_count / len(letters)
    latin_share = latin_count / len(letters)
    script_mix = arabic_count >= 3 and latin_count >= 3 and arabic_share >= 0.15 and latin_share >= 0.15
    if arabic_count >= 3 and arabic_share >= 0.15:
        found.add("ar")
    english_words, french_words = _latin_evidence(text)
    if english_words:
        found.add("en")
    if french_words:
        found.add("fr")
    if script_mix and not (english_words or french_words):
        found.add("und")
    return tuple(language for language in ("ar", "en", "fr") if language in found)


def classify_arabic_register(
    text: str,
    classifier: Callable[[str], tuple[str, float]] | None = None,
) -> tuple[str, float]:
    """Return fusha/dialect/uncertain; default is uncertain without evidence.

    A caller may inject an internally developed classifier. Unicode ranges are
    deliberately not used to claim that a sentence is Modern Standard Arabic.
    """
    if classifier is None:
        return "uncertain", 0.0
    status, confidence = classifier(text)
    if status not in {"fusha", "dialect", "uncertain"}:
        raise ValueError("Arabic register classifier returned an invalid status")
    if not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("Arabic register confidence must be in [0, 1]")
    return status, float(confidence)
