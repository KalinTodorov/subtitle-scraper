"""The search playground's mode switch: which retrieval mode a search runs in.

Three choices are the library's SearchModes, run without the Reranker so
each shows what that mode finds alone; `rerank` is hybrid search with the
configured Reranker re-scoring its candidates. Without a choice, the switch
stands where the Pipeline's own default search does: rerank when it searches
hybrid with a Reranker, else its default mode. The switch has no position for
semantic search reranked, so a Pipeline whose default that is (a Reranker but
no keyword Sink) starts at semantic, not reranked.
"""

from __future__ import annotations

from enum import StrEnum

from libai import Pipeline, SearchHit, SearchMode


class ModeChoice(StrEnum):
    """One position of the mode switch."""

    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"
    RERANK = "rerank"

    @property
    def mode(self) -> SearchMode:
        """The SearchMode this choice searches in (reranking re-scores hybrid's)."""
        return SearchMode.HYBRID if self is ModeChoice.RERANK else SearchMode(self.value)

    @property
    def rerank(self) -> bool:
        return self is ModeChoice.RERANK

    @property
    def score_meaning(self) -> str:
        """What a hit's score is in this mode, for the page to say."""
        return _SCORES[self]


_SCORES = {
    ModeChoice.SEMANTIC: "cosine similarity to the query's embedding",
    ModeChoice.KEYWORD: "BM25 score of the query's words",
    ModeChoice.HYBRID: "Reciprocal Rank Fusion of the semantic and keyword ranks",
    ModeChoice.RERANK: "the Reranker's score",
}


def default_choice(pipeline: Pipeline) -> ModeChoice:
    """The position of the switch nearest what `pipeline.search()` does without a mode."""
    retriever = pipeline.active_retriever
    if retriever.reranker is not None and retriever.default_mode is SearchMode.HYBRID:
        return ModeChoice.RERANK
    return ModeChoice(retriever.default_mode.value)


def found_by_label(hit: SearchHit, choice: ModeChoice) -> str:
    """Which searches found `hit`, and whether it was reranked, as the page says it."""
    searches = " + ".join(mode.value for mode in SearchMode if mode in hit.found_by)
    return f"{searches}, reranked" if choice.rerank else searches
