"""Sinhala-script and emoji detection."""
import re

SINHALA_RE = re.compile(r"[඀-෿]")


_EMOJI_RANGES = (
    (0x1F000, 0x1FAFF),
    (0x2600, 0x27BF),
    (0x2B00, 0x2BFF),
    (0x1F1E6, 0x1F1FF),
    (0x2190, 0x21FF),
    (0x2049, 0x2049),
    (0x203C, 0x203C),
    (0x20E3, 0x20E3),
)


def has_sinhala(text: str) -> bool:
    """True when the text contains at least one Sinhala-script character."""
    return bool(text) and bool(SINHALA_RE.search(text))


def has_emoji(text: str) -> bool:
    """True when the text contains at least one emoji / pictograph."""
    for ch in text or "":
        cp = ord(ch)
        for low, high in _EMOJI_RANGES:
            if low <= cp <= high:
                return True
    return False
