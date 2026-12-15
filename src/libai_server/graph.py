"""What the graph view draws: a Record's neighbourhood as cytoscape.js elements."""

from __future__ import annotations

from typing import Any

from libai import Neighbourhood
from libai_server.inspector import record_url


def elements(neighbourhood: Neighbourhood) -> list[dict[str, Any]]:
    """The nodes, then the edges, in the shape cytoscape.js takes (`{"data": {...}}`).

    A Record node is labelled with its title if it has one, links to the
    inspector (`href`), and is the `focus` if the neighbourhood is its own.
    """
    nodes: list[dict[str, Any]] = []
    for node in neighbourhood.nodes:
        data: dict[str, Any] = {
            "id": node.id,
            "label": node.title or node.name,
            "kind": node.kind,
            "focus": node.key == neighbourhood.key,
        }
        if node.key is not None:
            data["href"] = record_url(node.key)
        nodes.append({"data": data})
    edges = [
        {
            "data": {
                "id": f"{link.source}-{link.relationship}-{link.target}",
                "source": link.source,
                "target": link.target,
                "label": link.relationship,
            }
        }
        for link in neighbourhood.links
    ]
    return nodes + edges
