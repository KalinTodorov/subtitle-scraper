"""What the graph view draws: a Record's neighbourhood as cytoscape.js elements."""

from __future__ import annotations

from typing import Any

from libai import Neighbourhood, RecordKey
from libai_server.inspector import record_url


def graph_url(key: RecordKey) -> str:
    """The graph view of the Record `key`'s neighbourhood."""
    return "/graph" + record_url(key).removeprefix("/records")


def elements(neighbourhood: Neighbourhood) -> list[dict[str, Any]]:
    """The nodes, then the edges, in the shape cytoscape.js takes (`{"data": {...}}`).

    A Record node is labelled with its title if it has one, links to the
    inspector (`href`), and is the `focus` if the neighbourhood is its own.
    """
    nodes: list[dict[str, Any]] = []
    for node in neighbourhood.nodes:
        data: dict[str, Any] = {
            "id": node.id,
            "label": node.label,
            "kind": node.kind,
            "focus": node.key == neighbourhood.key,
        }
        if node.key is not None:
            data["href"] = record_url(node.key)
        nodes.append({"data": data})
    edges = [
        {
            "data": {
                "id": f"{link.start}-{link.relationship}-{link.end}",
                "source": link.start,
                "target": link.end,
                "label": link.relationship,
            }
        }
        for link in neighbourhood.links
    ]
    return nodes + edges
