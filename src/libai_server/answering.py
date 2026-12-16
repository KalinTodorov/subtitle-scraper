"""Answers from retrieved Chunks, with numbered citations back to them (ADR 0005).

The Answerer numbers the Chunks a search returned, asks a Provider (an LLM
behind an API) to answer from them and to cite them as [1], [2], and then
reads the citations back out of the reply ([1, 2] names two). A citation is
linked only when its number names a Chunk that was sent, so every link leads
to a real Chunk and its Position; any other bracketed number stays plain text.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from libai import SearchHit

SYSTEM_PROMPT = (
    "You answer questions using only the numbered sources you are given. "
    "Cite each claim with the number of its source in square brackets, like [1] or [2][3]. "
    "If the sources do not answer the question, say so. Answer in the question's language."
)

#: One bracket of citations: [1], or a list such as [1, 2].
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class AnswerError(Exception):
    """An answer could not be had: the provider refused, rate-limited or was unreachable.

    The message is for the person who asked, and never holds the API key.
    """


class Provider(Protocol):
    """An LLM that completes a prompt under a system instruction."""

    async def complete(self, system: str, prompt: str, model: str | None = None) -> str:
        """The reply of `model`, or of the provider's own when None.

        Raises AnswerError when there is none.
        """
        ...


@dataclass(frozen=True)
class Citation:
    """A [number] in the answer that names one of the Chunks sent."""

    number: int
    hit: SearchHit


#: The answer's text in order: plain stretches, and the Citations between them.
type Part = str | Citation


@dataclass(frozen=True)
class Answer:
    question: str
    parts: Sequence[Part]
    #: The Chunks the provider was given, numbered from 1 in this order.
    chunks: Sequence[SearchHit]

    @property
    def cited(self) -> set[int]:
        """The numbers of the Chunks the answer cites."""
        return {part.number for part in self.parts if isinstance(part, Citation)}


class Answerer:
    """Answers a question from the Chunks a search returned, through `provider`.

    `models` are the models a question may pick, the first being the default; with
    none, the provider's own model answers and none can be picked.
    """

    def __init__(self, provider: Provider, models: Sequence[str] = ()) -> None:
        self.provider = provider
        self.models = tuple(models)

    async def answer(
        self, question: str, chunks: Sequence[SearchHit], model: str | None = None
    ) -> Answer:
        """Raises AnswerError when the provider has no reply, or `model` is not offered."""
        if model is not None and model not in self.models:
            raise AnswerError(f"Model {model!r} is not offered: pick one of the list")
        reply = await self.provider.complete(SYSTEM_PROMPT, prompt(question, chunks), model)
        return Answer(question=question, parts=_parts(reply, chunks), chunks=chunks)


def prompt(question: str, chunks: Sequence[SearchHit]) -> str:
    """The question under its Chunks, each numbered from 1 with its Record and Position.

    The model is told of "sources": the word it knows for what an answer cites.
    """
    blocks = [
        f"[{number}] ({hit.chunk.key}, {hit.chunk.position})\n{hit.chunk.text}"
        for number, hit in enumerate(chunks, start=1)
    ]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def _parts(reply: str, chunks: Sequence[SearchHit]) -> list[Part]:
    parts: list[Part] = []
    plain = 0

    def text(stretch: str) -> None:
        if stretch:
            parts.append(stretch)

    for match in _CITATION.finditer(reply):
        numbers = [int(n) for n in match.group(1).split(",")]
        real = [n for n in numbers if 1 <= n <= len(chunks)]
        if not real:
            continue  # names no Chunk sent: left in the plain text
        text(reply[plain : match.start()])
        parts.extend(Citation(number=n, hit=chunks[n - 1]) for n in real)
        # Of a list, the numbers that name no Chunk sent stay plain text.
        text("".join(f"[{n}]" for n in numbers if n not in real))
        plain = match.end()
    text(reply[plain:])
    return parts
