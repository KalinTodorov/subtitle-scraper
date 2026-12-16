"""The search playground's choice: which retrieval mode a search runs in, whether to
expand it through the graph, and whether to rerank.

The mode is one of the library's SearchModes. Graph expansion and reranking are not
modes but steps after any of them: expansion adds Records a graph relates to the ones
found, and the configured Reranker re-scores the candidates. So the page asks them apart,
a mode switch and two checkboxes. Without a choice, the switch and the rerank checkbox
stand where the Pipeline's own default search does: its default mode, reranked when it
has a Reranker. Expansion is never the default: it is asked for.
"""

from __future__ import annotations

from dataclasses import dataclass

from libai import Pipeline, SearchHit, SearchMode

_SCORES = {
    SearchMode.SEMANTIC: "cosine similarity to the query's embedding",
    SearchMode.KEYWORD: "BM25 score of the query's words",
    SearchMode.HYBRID: "Reciprocal Rank Fusion of the semantic and keyword ranks",
}


@dataclass(frozen=True)
class SearchChoice:
    """What one search runs: a mode, expanded through the graph or not, reranked or not."""

    mode: SearchMode
    rerank: bool
    expand: bool = False

    @classmethod
    def of(
        cls,
        pipeline: Pipeline,
        mode: SearchMode | None,
        rerank: bool | None,
        expand: bool = False,
    ) -> SearchChoice:
        """The search the page asked for, the Pipeline's default filling what it did not.

        A form always sends its mode, and its checkbox only when ticked, so a mode
        without `rerank` means not reranked; with neither, the Pipeline's default.
        """
        retriever = pipeline.active_retriever
        if rerank is None:
            rerank = mode is None and retriever.reranker is not None
        return cls(retriever.default_mode if mode is None else mode, rerank, expand)

    @property
    def score_meaning(self) -> str:
        """What a hit's score is in this search, for the page to say."""
        return "the Reranker's score" if self.rerank else _SCORES[self.mode]

    @property
    def label(self) -> str:
        """The search as the page names it."""
        steps = [f"{self.mode.value} search"]
        if self.expand:
            steps.append("expanded through the graph")
        if self.rerank:
            steps.append("reranked")
        return ", ".join(steps)

    def found_by(self, hit: SearchHit) -> str:
        """Which searches found `hit`, and whether it was reranked."""
        searches = " + ".join(mode.value for mode in SearchMode if mode in hit.found_by)
        return f"{searches}, reranked" if self.rerank else searches

    @staticmethod
    def related(hit: SearchHit) -> str | None:
        """What brought `hit` in through the graph, if expansion did."""
        if hit.related is None:
            return None
        via = hit.related.via
        return f"related to {hit.related.seed} through {via.kind} {via.name}"
