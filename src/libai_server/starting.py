"""What a run started from the run history page fetches: the Sources chosen, each maybe narrowed.

The form names each chosen Source (`source`) and, for any of them, settings
to change in its `sources:` section, written as YAML (`settings.<source>`):
`country: Kenya`, `start_date: 2020-01-01`, `max_records: 50`. A Source with
settings is fetched through a Connector built from its section with them
merged in, so the server needs to know no Connector type. The run then
removes none of that Source's Records (`Pipeline.run(connectors=...)`).
The page never shows a section's values: `${VAR}`s in them are already resolved.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import yaml

from libai import ConfigError, Connector, Pipeline, build_connector

#: Settings that would make a narrowed Connector another Source, or another kind of one.
UNCHANGEABLE = ("type", "name")


class RunRequestError(ValueError):
    """The form asks for a run that cannot start: no Source chosen, or a setting refused."""


def chosen_connectors(
    form: Mapping[str, Sequence[str]],
    pipeline: Pipeline,
    sections: Mapping[str, Mapping[str, Any]],
) -> Sequence[Connector] | None:
    """The Connectors the run fetches from; None for a full run (every Source, none narrowed).

    `sections` maps each Source to its `sources:` section; a Source without one
    can be chosen but not narrowed.
    """
    own = {connector.source: connector for connector in pipeline.connectors}
    names = list(dict.fromkeys(form.get("source", [])))
    if not names:
        raise RunRequestError("Choose at least one Source to run")
    unknown = [name for name in names if name not in own]
    if unknown:
        raise RunRequestError(f"No Source {', '.join(unknown)} is configured")
    connectors: list[Connector] = []
    for name in names:
        text = "".join(form.get(f"settings.{name}", []))
        if not text.strip():
            connectors.append(own[name])
        elif name not in sections:
            raise RunRequestError(f"Source {name} cannot be narrowed: its section is not known")
        else:
            connectors.append(_narrowed(name, sections[name], text))
    if set(names) == set(own) and all(c is own[c.source] for c in connectors):
        return None
    return connectors


def _narrowed(name: str, section: Mapping[str, Any], text: str) -> Connector:
    """The Connector `section` describes, with the settings `text` changes."""
    try:
        settings = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise RunRequestError(f"Source {name}: settings are not YAML: {exc}") from exc
    if not isinstance(settings, dict):
        raise RunRequestError(f"Source {name}: write settings as `key: value` lines")
    fixed = [key for key in UNCHANGEABLE if key in settings]
    if fixed:
        raise RunRequestError(f"Source {name}: {', '.join(fixed)} cannot be changed for one run")
    try:
        return build_connector({**section, **settings})
    except ConfigError as exc:
        raise RunRequestError(f"Source {name}: {exc}") from exc
