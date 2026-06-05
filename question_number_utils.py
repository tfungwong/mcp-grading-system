"""Utilities for normalizing and matching question numbers.

Goal: make question numbering consistent across OCR / vision-LLM / DeepSeek parsing.

Examples that should normalize to the same key:
- "Q1" / "Question 1" / "1." / "1" -> "1"
- "1(a)" / "1a" / "1 ( a )" -> "1a"
- "2(b)(ii)" / "2b(ii)" -> "2bii"

We keep the normalization intentionally conservative: it focuses on common exam patterns
(digits + optional sub-part tokens). If a string has no leading digits, we fall back to a
cleaned alphanumeric representation.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, Optional, Tuple


_PREFIX_RE = re.compile(r"^(?:question|ques|q)\s*", re.IGNORECASE)
_LEADING_DIGITS_RE = re.compile(r"^(\d+)(.*)$")

# Roman numeral lookup (covers I–XXX, longest match first to avoid prefix clash)
_ROMAN_LOOKUP: list[tuple[str, int]] = [
    ("xxix", 29), ("xxviii", 28), ("xxvii", 27), ("xxvi", 26), ("xxv", 25),
    ("xxiv", 24), ("xxiii", 23), ("xxii", 22), ("xxi", 21), ("xx", 20),
    ("xix", 19), ("xviii", 18), ("xvii", 17), ("xvi", 16), ("xv", 15),
    ("xiv", 14), ("xiii", 13), ("xii", 12), ("xi", 11), ("x", 10),
    ("ix", 9), ("viii", 8), ("vii", 7), ("vi", 6), ("v", 5),
    ("iv", 4), ("iii", 3), ("ii", 2), ("i", 1),
]


def _roman_to_int(s: str) -> Optional[int]:
    """Return Arabic integer if *s* (lowercase) is a standalone Roman numeral I–XXIX, else None."""
    if not re.match(r'^[ivxl]+$', s):
        return None
    for roman, val in _ROMAN_LOOKUP:
        if s == roman:
            return val
    return None


def normalize_question_number(raw: Optional[str]) -> str:
    """Normalize a question identifier to a canonical key used for matching.

    Returns an empty string if input is falsy after trimming.
    """

    if raw is None:
        return ""

    s = str(raw).strip()
    if not s:
        return ""

    # Common CJK wrappers
    s = s.replace("第", "").replace("題", "")

    # Normalize full-width punctuation/brackets
    s = (
        s.replace("（", "(")
        .replace("）", ")")
        .replace("【", "[")
        .replace("】", "]")
        .replace("，", ",")
        .replace("。", ".")
        .replace("：", ":")
    )

    # OCR specific fixes for common Q-number typos
    # Qi... -> Q1... (e.g. "Qi" -> "Q1", "Q l" -> "Q1")
    if re.match(r'^q\s*[il]', s, re.IGNORECASE):
        s = re.sub(r'^q\s*[il]', 'Q1', s, count=1, flags=re.IGNORECASE)

    s = _PREFIX_RE.sub("", s).strip().lower()

    # Remove obvious separators/spaces
    s = re.sub(r"\s+", "", s)

    # Strip trailing punctuation like '.' ')' ':' '-' etc.
    s = s.strip(".:-_)")

    m = _LEADING_DIGITS_RE.match(s)
    if not m:
        # Try Roman numeral prefix (e.g. "iii(a)" → 3, rest "(a)")
        roman_m = re.match(r'^([ivxl]+)(.*)', s)
        if roman_m:
            arabic = _roman_to_int(roman_m.group(1))
            if arabic is not None:
                s = str(arabic) + roman_m.group(2)
                m = _LEADING_DIGITS_RE.match(s)
        if not m:
            # No leading digits and not Roman – fallback to alnum only
            return re.sub(r"[^a-z0-9]+", "", s)

    num = m.group(1)
    rest = m.group(2)

    # Extract tokens in order from patterns like:
    #  - (a) (i) (ii)
    #  - a, b, c
    #  - i, ii, iii (roman)
    tokens: list[str] = []

    # Convert things like ")(" into ") (" so finds both
    rest = rest.replace(")(", ")(")

    # Pull parenthesized tokens first, then remaining trailing letters/digits
    for paren_token in re.findall(r"\(([a-z0-9ivx]+)\)", rest):
        tokens.append(paren_token)

    # Remove parenthesized segments for trailing parse
    rest_wo_parens = re.sub(r"\([a-z0-9ivx]+\)", "", rest)

    # Remove separators
    rest_wo_parens = re.sub(r"[^a-z0-9]+", "", rest_wo_parens)
    if rest_wo_parens:
        tokens.append(rest_wo_parens)

    return num + "".join(tokens)


def build_normalized_map(items: Iterable[Dict], key: str = "question_number") -> Dict[str, Dict]:
    """Build a mapping {normalized_question_number -> item}.

    If duplicates exist after normalization, the first one wins (stable).
    """

    mapping: Dict[str, Dict] = {}
    for item in items:
        raw = item.get(key)
        norm = normalize_question_number(raw)
        if norm and norm not in mapping:
            mapping[norm] = item
    return mapping


def question_sort_key(raw: Optional[str]) -> Tuple[int, int, str]:
    """Sort key for question numbers.

    Goal: always sort like 1,2,3,...,10,11,... and keep sub-tokens stable (e.g., 1,1a,1b,2).

    Returns a tuple (group, number, suffix):
    - group: 0 for items with leading digits, 1 otherwise
    - number: parsed integer value, or a large sentinel
    - suffix: remaining token part for tie-breaking
    """

    norm = normalize_question_number(raw)
    if not norm:
        return (1, 10**9, "")

    m = re.match(r"^(\d+)(.*)$", norm)
    if not m:
        return (1, 10**9, norm)

    num = int(m.group(1))
    suffix = m.group(2) or ""
    return (0, num, suffix)
