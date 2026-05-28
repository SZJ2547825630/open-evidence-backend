from __future__ import annotations

from typing import Iterable, List


DOI_HYPHEN_TRANSLATION = str.maketrans({
    "‐": "-",  # U+2010
    "‑": "-",  # U+2011
    "‒": "-",  # U+2012
    "–": "-",  # U+2013
    "—": "-",  # U+2014
    "―": "-",  # U+2015
    "﹘": "-",  # U+FE58
    "﹣": "-",  # U+FE63
    "－": "-",  # U+FF0D
})


def normalize_doi(doi: str | None) -> str:
    """Normalize DOI text for stable equality checks."""
    if not doi:
        return ""
    return str(doi).strip().translate(DOI_HYPHEN_TRANSLATION)


def normalize_dois(dois: Iterable[str | None]) -> List[str]:
    """Normalize, drop empties, and deduplicate DOIs while preserving order."""
    normalized: List[str] = []
    seen = set()
    for doi in dois:
        value = normalize_doi(doi)
        if value and value not in seen:
            seen.add(value)
            normalized.append(value)
    return normalized
