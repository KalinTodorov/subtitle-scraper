"""Finding the Indicators a text mentions: a MentionFinder that matches their names.

An Indicator is mentioned where its full name or its code appears in the text,
ignoring case, with any run of whitespace (a line break, say) standing for the
space in a name. Where one name is part of a longer one that also appears, the
longer one is the mention. Text that only paraphrases a name ("GDP growth" for
"GDP growth (annual %)") mentions nothing: that is what a smarter MentionFinder
would add (ADR 0012).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Set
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
        self._codes: dict[str, str] = {}

    async def open(self) -> None:
        names: dict[str, str] = {}
        async with await open_components([self._indicators]):
            async for record in self._indicators.fetch():
                code = record.key.source_id
                names[code] = code
                name = record.metadata.get("name")
                if isinstance(name, str) and name.strip():
                    names[name] = code
        self._codes = {_normal(name): code for name, code in names.items()}
        self._pattern = _alternation(names) if names else None

    async def close(self) -> None:
        self._pattern = None
        self._codes = {}

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    async def find(self, text: str) -> Set[str]:
        if self._pattern is None:
            return frozenset()
        found = (self._codes.get(_normal(m.group())) for m in self._pattern.finditer(text))
        return frozenset(code for code in found if code is not None)


def _normal(name: str) -> str:
    """A name as matching sees it: lower case, each run of whitespace one space."""
    return " ".join(name.split()).lower()


def _alternation(names: Mapping[str, str]) -> re.Pattern[str]:
    """One pattern for every name, longest first, so the longest name at a place wins.

    A name must stand alone: no letter or digit right before or after it.
    """
    alternatives = sorted({_normal(name) for name in names}, key=len, reverse=True)
    escaped = (r"\s+".join(re.escape(word) for word in name.split(" ")) for name in alternatives)
    return re.compile(rf"(?<!\w)(?:{'|'.join(escaped)})(?!\w)", re.IGNORECASE)
