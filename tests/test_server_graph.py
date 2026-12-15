"""The graph view of a Record's neighbourhood, through HTTP as a browser would use it."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from test_pipeline_skip import folder_with_two_files
from test_record_neighbourhood import TinyGraph, pipeline
from test_server import browser

from libai.sinks.memory import MemorySink, MemorySinkConfig


def elements(page: str) -> list[dict[str, Any]]:
    """The nodes and edges the page hands cytoscape.js."""
    found = re.search(r'<script type="application/json" id="elements">(.*?)</script>', page, re.S)
    assert found, "the page carries its graph as JSON"
    data: list[dict[str, Any]] = json.loads(found.group(1))
    return data


async def test_the_graph_page_draws_the_neighbourhood_and_links_records(tmp_path: Path) -> None:
    built = pipeline(folder_with_two_files(tmp_path), MemorySink(MemorySinkConfig()), TinyGraph())
    await built.run()

    async with browser(built) as client:
        page = (await client.get("/graph/files/roads.txt")).text

    assert "cytoscape" in page
    drawn = [item["data"] for item in elements(page)]
    record, kenya, about = drawn
    assert (record["label"], record["kind"], record["href"]) == (
        "files:roads.txt",
        "Record",
        "/records/files/roads.txt",
    ), "a Record node opens the Record in the inspector"
    assert record["focus"] is True, "the Record whose neighbourhood it is stands out"
    assert (kenya["label"], kenya["kind"]) == ("Kenya", "Country") and "href" not in kenya
    assert (about["source"], about["target"], about["label"]) == (
        record["id"],
        kenya["id"],
        "ABOUT",
    )
    assert 'href="/records/files/roads.txt"' in page, "the nodes are listed as links too"


async def test_a_record_the_graph_does_not_hold_is_not_found(tmp_path: Path) -> None:
    built = pipeline(folder_with_two_files(tmp_path), MemorySink(MemorySinkConfig()), TinyGraph())

    async with browser(built) as client:
        assert (await client.get("/graph/files/roads.txt")).status_code == 404


async def test_without_a_graph_sink_the_page_says_so(tmp_path: Path) -> None:
    built = pipeline(folder_with_two_files(tmp_path), MemorySink(MemorySinkConfig()))

    async with browser(built) as client:
        response = await client.get("/graph/files/roads.txt")

    assert response.status_code == 200
    assert "none of the configured Sinks can show a neighbourhood" in response.text


async def test_the_record_page_links_to_its_graph(tmp_path: Path) -> None:
    built = pipeline(folder_with_two_files(tmp_path), MemorySink(MemorySinkConfig()), TinyGraph())
    await built.run()

    async with browser(built) as client:
        page = (await client.get("/records/files/roads.txt")).text

    assert 'href="/graph/files/roads.txt"' in page
