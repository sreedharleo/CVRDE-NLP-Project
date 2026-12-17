import re
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class CleanedText:
    original: str
    raw_text: str
    cleaned_text: str
    wake_word: Optional[str]


def clean_command(
    text: str,
    wake_word: str = "peaches",
    filler_words: Optional[List[str]] = None,
) -> CleanedText:
    """Detect and strip wake word, lowercase, and remove filler words."""
    original = (text or "").strip()
    lowered = original.lower()

    detected_wake: Optional[str] = None
    wake_pattern = re.compile(
        rf"^(?:hey\s+|hi\s+|ok\s+|okay\s+)?{re.escape(wake_word.lower())}[\s,:\-!?.]+",
        re.IGNORECASE,
    )
    match = wake_pattern.match(lowered)
    if match:
        detected_wake = wake_word.lower()
        stripped = lowered[match.end():].strip()
    else:
        # Also detect wake word anywhere at the start without punctuation
        exact_start = re.compile(rf"^{re.escape(wake_word.lower())}\b[\s,:\-!?.]*", re.IGNORECASE)
        m2 = exact_start.match(lowered)
        if m2:
            detected_wake = wake_word.lower()
            stripped = lowered[m2.end():].strip()
        else:
            stripped = lowered

    raw_text = stripped if stripped else lowered

    cleaned = raw_text
    if filler_words:
        # Sort multi-word fillers first so "can you" strips before "you"
        sorted_fillers = sorted(filler_words, key=len, reverse=True)
        for fw in sorted_fillers:
            fw_clean = fw.strip().lower()
            if not fw_clean:
                continue
            cleaned = re.sub(rf"\b{re.escape(fw_clean)}\b", " ", cleaned)

    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.!?")
    if not cleaned:
        cleaned = raw_text

    return CleanedText(
        original=original,
        raw_text=raw_text,
        cleaned_text=cleaned,
        wake_word=detected_wake,
    )
