"""Answers from retrieved Chunks, with numbered citations back to them (ADR 0005).

The Answerer numbers the Chunks a search returned, asks a Provider (an LLM
behind an API) to answer from them and to cite them as [1], [2], and then
reads the citations back out of the reply. A citation is linked only when its
number names a Chunk that was sent, so every link leads to a real Chunk and
its Position; any other bracketed number stays plain text.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from libai import SearchHit

SYSTEM = (
    "You answer questions using only the numbered sources you are given. "
    "Cite each claim with the number of its source in square brackets, like [1] or [2][3]. "
    "If the sources do not answer the question, say so. Answer in the question's language."
)

_CITATION = re.compile(r"\[(\d+)\]")


class AnswerError(Exception):
    """An answer could not be had: the provider refused, rate-limited or was unreachable.

    The message is for the person who asked, and never holds the API key.
    """


class Provider(Protocol):
    """An LLM that completes a prompt under a system instruction."""

    async def complete(self, system: str, prompt: str) -> str:
        """The model's reply. Raises AnswerError when there is none."""
        ...


@dataclass(frozen=True)
class Citation:
    """A [number] in the answer that names one of the Sources sent."""

    number: int
    hit: SearchHit


#: The answer's text in order: plain stretches, and the Citations between them.
type Part = str | Citation


@dataclass(frozen=True)
class Answer:
    question: str
    parts: Sequence[Part]
    #: The Chunks the provider was given, numbered from 1 in this order.
    sources: Sequence[SearchHit]

    @property
    def cited(self) -> set[int]:
        """The numbers of the Sources the answer cites."""
        return {part.number for part in self.parts if isinstance(part, Citation)}


class Answerer:
    """Answers a question from the Chunks a search returned, through `provider`."""

    def __init__(self, provider: Provider) -> None:
        self.provider = provider

    async def answer(self, question: str, sources: Sequence[SearchHit]) -> Answer:
        """Raises AnswerError when the provider has no reply."""
        reply = await self.provider.complete(SYSTEM, prompt(question, sources))
        return Answer(question=question, parts=_parts(reply, sources), sources=sources)


def prompt(question: str, sources: Sequence[SearchHit]) -> str:
    """The question under its sources, each numbered from 1 with its Record and Position."""
    blocks = [
        f"[{number}] ({hit.chunk.key}, {hit.chunk.position})\n{hit.chunk.text}"
        for number, hit in enumerate(sources, start=1)
    ]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def _parts(reply: str, sources: Sequence[SearchHit]) -> list[Part]:
    parts: list[Part] = []
    plain = 0
    for match in _CITATION.finditer(reply):
        number = int(match.group(1))
        if not 1 <= number <= len(sources):
            continue  # names no Source sent: left in the plain text
        if match.start() > plain:
            parts.append(reply[plain : match.start()])
        parts.append(Citation(number=number, hit=sources[number - 1]))
        plain = match.end()
    if plain < len(reply):
        parts.append(reply[plain:])
    return parts
