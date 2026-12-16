"""The answer view: an LLM answer from the retrieved Chunks, citing them by number.

The provider is a fake here, standing in for OpenRouter (which test_openrouter covers).
"""

from __future__ import annotations

import re

from test_filtered_search import TEXT, make_pipeline
from test_server import browser

from libai_server.answering import Answerer, AnswerError


class Scripted:
    """A provider that replies with a fixed text, and keeps the prompts it was sent."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []
        self.models: list[str | None] = []

    async def complete(self, system: str, prompt: str, model: str | None = None) -> str:
        self.prompts.append(prompt)
        self.models.append(model)
        return self.reply


class Failing:
    """A provider whose every request fails, as a rate-limited one does."""

    async def complete(self, system: str, prompt: str, model: str | None = None) -> str:
        raise AnswerError("OpenRouter is rate-limiting requests (429): try again later")


def citations(page: str) -> list[str]:
    """The anchors the answer's numbered citations link to, in order."""
    return re.findall(r'<a class="cite" href="#(chunk-\d+)">', page)


async def test_the_answer_cites_the_retrieved_chunks_it_used() -> None:
    provider = Scripted("Rural roads shorten trips to the health post [1][2].")
    pipeline = make_pipeline()
    async with browser(pipeline, answerer=Answerer(provider)) as client:
        await pipeline.run()
        page = (await client.get("/answer", params={"q": "rural roads", "country": "Kenya"})).text

    assert "Rural roads shorten trips to the health post" in page
    assert citations(page) == ["chunk-1", "chunk-2"]
    sources = re.findall(r'<li id="(chunk-\d+)"(.*?)</li>', page, re.S)
    assert [anchor for anchor, _ in sources] == ["chunk-1", "chunk-2"]
    for _, source in sources:
        assert re.search(r'href="/records/catalog/kenya-(en|fr)"', source), "links its Record"
        assert f"chars 0-{len(TEXT)}" in source, "shows its Position"
    assert "[1]" in provider.prompts[0] and TEXT in provider.prompts[0], "Chunks are numbered"


async def test_a_citation_to_no_retrieved_chunk_is_not_linked() -> None:
    provider = Scripted("Roads help [1], as do bridges [7] and [0].")
    pipeline = make_pipeline()
    async with browser(pipeline, answerer=Answerer(provider)) as client:
        await pipeline.run()
        page = (await client.get("/answer", params={"q": "rural roads", "k": 2})).text

    assert citations(page) == ["chunk-1"]
    assert "[7]" in page and "[0]" in page, "kept as plain text"


async def test_a_citation_may_name_several_chunks_at_once() -> None:
    provider = Scripted("Roads help [1, 2] and [2,9].")
    pipeline = make_pipeline()
    async with browser(pipeline, answerer=Answerer(provider)) as client:
        await pipeline.run()
        page = (await client.get("/answer", params={"q": "rural roads", "k": 3})).text

    assert citations(page) == ["chunk-1", "chunk-2", "chunk-2"]
    assert "[2,9]" not in page and "[9]" in page, "of a list, only real Chunks are linked"


async def test_the_answer_text_is_escaped() -> None:
    provider = Scripted("<script>alert(1)</script> roads [1]")
    pipeline = make_pipeline()
    async with browser(pipeline, answerer=Answerer(provider)) as client:
        await pipeline.run()
        page = (await client.get("/answer", params={"q": "rural roads"})).text

    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page and citations(page) == ["chunk-1"]


async def test_a_failed_answer_request_says_so_on_the_page() -> None:
    pipeline = make_pipeline()
    async with browser(pipeline, answerer=Answerer(Failing())) as client:
        await pipeline.run()
        response = await client.get("/answer", params={"q": "rural roads"})
        assert (await client.get("/")).status_code == 200, "the server keeps serving"

    assert response.status_code == 200
    assert "rate-limiting" in response.text and not citations(response.text)


async def test_without_an_answerer_the_page_says_how_to_set_one_up() -> None:
    pipeline = make_pipeline()
    async with browser(pipeline) as client:
        await pipeline.run()
        response = await client.get("/answer", params={"q": "rural roads"})

    assert response.status_code == 200
    assert "OPENROUTER_API_KEY" in response.text


async def test_no_retrieved_chunks_means_no_llm_request() -> None:
    provider = Scripted("unused")
    pipeline = make_pipeline()
    async with browser(pipeline, answerer=Answerer(provider)) as client:
        await pipeline.run()
        page = (await client.get("/answer", params={"q": "roads", "country": "Nowhere"})).text

    assert provider.prompts == [] and "No Chunks" in page


async def test_an_empty_question_shows_the_form_without_asking() -> None:
    provider = Scripted("unused")
    async with browser(make_pipeline(), answerer=Answerer(provider)) as client:
        page = (await client.get("/answer", params={"q": "  "})).text

    assert "<form" in page and provider.prompts == []


MODELS = ("openrouter/free", "deepseek/deepseek-v4-flash")


async def test_the_page_offers_the_models_and_starts_on_the_first() -> None:
    provider = Scripted("Roads help [1].")
    pipeline = make_pipeline()
    async with browser(pipeline, answerer=Answerer(provider, MODELS)) as client:
        await pipeline.run()
        page = (await client.get("/answer", params={"q": "rural roads"})).text

    assert '<option value="openrouter/free" selected>openrouter/free (free)</option>' in page
    assert '<option value="deepseek/deepseek-v4-flash">deepseek/deepseek-v4-flash</option>' in page
    assert provider.models == ["openrouter/free"]


async def test_the_question_is_answered_by_the_model_picked() -> None:
    provider = Scripted("Roads help [1].")
    pipeline = make_pipeline()
    async with browser(pipeline, answerer=Answerer(provider, MODELS)) as client:
        await pipeline.run()
        params = {"q": "rural roads", "model": "deepseek/deepseek-v4-flash"}
        page = (await client.get("/answer", params=params)).text

    assert provider.models == ["deepseek/deepseek-v4-flash"]
    assert '<option value="deepseek/deepseek-v4-flash" selected>' in page


async def test_a_model_not_offered_is_refused_without_asking() -> None:
    provider = Scripted("unused")
    pipeline = make_pipeline()
    async with browser(pipeline, answerer=Answerer(provider, MODELS)) as client:
        await pipeline.run()
        params = {"q": "rural roads", "model": "openai/gpt-5-pro"}
        page = (await client.get("/answer", params=params)).text

    assert provider.prompts == [] and "not offered" in page
