"""Finding the Indicators a text mentions: a MentionFinder that matches their names.

An Indicator is mentioned where its full name or its code appears in the text,
ignoring case, with any run of whitespace (a line break, say) standing for the
space in a name. Where one name is part of a longer one that also appears, the
longer one is the mention. Text that only paraphrases a name ("GDP growth" for
"GDP growth (annual %)") mentions nothing: that is what a smarter MentionFinder
would add (ADR 0012).

Matching is one Chunk at a time, so a name cut in two by a Chunk boundary is
missed (overlapping Chunks make that rarer).
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterable, Set
from typing import Self

from libai.core import Connector, open_components


class IndicatorNameMatcher:
    """Matches the names and codes of the Indicators one Connector yields.

    The names are read when the matcher opens: every Record the Connector
    fetches is an Indicator, its code the Record's `source_id` and its name
    `metadata["name"]` (as the WdiIndicatorConnector writes it). Nothing is
    downloaded beyond the list `fetch` reads.
    """

    def __init__(self, indicators: Connector) -> None:
        self._indicators = indicators
        self._pattern: re.Pattern[str] | None = None
        #: Each name (and code) as matching sees it, and the Indicators it names:
        #: two Indicators may share a name, and a mention of it mentions both.
        self._codes: dict[str, set[str]] = {}

    async def open(self) -> None:
        codes: dict[str, set[str]] = {}
        async with await open_components([self._indicators]):
            async for record in self._indicators.fetch():
                code = record.key.source_id
                name = record.metadata.get("name")
                for said in (code, name if isinstance(name, str) else ""):
                    if said.strip():
                        codes.setdefault(_normal(said), set()).add(code)
        self._codes = codes
        self._pattern = _alternation(codes) if codes else None

    async def close(self) -> None:
        self._pattern = None
        self._codes = {}

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    async def find(self, text: str) -> Set[str]:
        # Thousands of alternatives take milliseconds a Chunk: off the event
        # loop, so concurrent Records go on while one is matched.
        return await asyncio.to_thread(self._find, text)

    def _find(self, text: str) -> frozenset[str]:
        if self._pattern is None:
            return frozenset()
        found: set[str] = set()
        for match in self._pattern.finditer(text):
            found |= self._codes.get(_normal(match.group()), set())
        return frozenset(found)


def _normal(name: str) -> str:
    """A name as matching sees it: lower case, each run of whitespace one space."""
    return " ".join(name.split()).lower()


def _alternation(names: Iterable[str]) -> re.Pattern[str]:
    """One pattern for every name, longest first, so the longest name at a place wins.

    A name must stand alone: no letter or digit right before or after it, nor
    a dot that joins it to one, so the code `NY.GDP.MKTP.CD` is not found
    inside `NY.GDP.MKTP.CD.XD`. A dot that ends a sentence is no join.
    """
    alternatives = sorted(names, key=len, reverse=True)
    escaped = (r"\s+".join(re.escape(word) for word in name.split(" ")) for name in alternatives)
    return re.compile(rf"(?<!\w)(?<!\w\.)(?:{'|'.join(escaped)})(?!\.?\w)", re.IGNORECASE)
