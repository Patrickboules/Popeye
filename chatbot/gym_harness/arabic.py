"""Arabic spelling rules shared by the safety checks and the note search."""
from __future__ import annotations

import re

_MARKS = re.compile(r"[\u064B-\u065F\u0670\u0640]")  # diacritics and the stretching character
_FOLD = str.maketrans("أإآٱىةؤئ٠١٢٣٤٥٦٧٨٩’", "اااايهوي0123456789'")
_ARABIC = re.compile(r"[\u0600-\u06FF]")


def normalize(text: str) -> str:
    """One spelling for letters people write in several ways. Other text is unchanged."""
    return _MARKS.sub("", text).translate(_FOLD)


def is_arabic(text: str) -> bool:
    return bool(_ARABIC.search(text))


_STANDARD = re.compile(r"(?<!\w)(كيف|ما هي|ما هو|ما|هل|ماذا|لماذا|متي|كم|اريد|احتاج|ارغب|يمكنني|لدي|استطيع|سوف|الذي|التي|يولمني|تولمني|لست)(?!\w)")
_EGYPTIAN = re.compile(r"(?<!\w)(عايزه?|عاوزه?|محتاجه?|ازاي|ايه|ليه|امتي|فين|مش|ده|دي|دلوقتي|النهارده|امبارح|بكره|طب|كده|عشان|علشان|كام|بتاع\w*|معنديش|ينفع)(?!\w)")


def language_of(text: str) -> str:
    """English, Egyptian Arabic or Standard Arabic. Unclear Arabic counts as Egyptian."""
    if len(re.findall(r"[a-z]", text, re.I)) >= len(_ARABIC.findall(text)):
        return "English"
    t = normalize(text)
    return "Standard Arabic" if _STANDARD.search(t) and not _EGYPTIAN.search(t) else "Egyptian Arabic"
