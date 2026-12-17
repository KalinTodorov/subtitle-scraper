"""What a run started from the run history page fetches: the Sources chosen, each maybe narrowed.

The form names each chosen Source (`source`), or the one Source a card's own
button runs (`only`). Settings to change in a Source's `sources:` section come
two ways, merged: one input per setting its Connector's config declares
(`set.<source>.<setting>`; blank keeps the configured value), and, for any
other setting, YAML (`settings.<source>`). The inputs are worked out from the
config model (`narrowing_fields`), so the server needs to know no Connector
type. A Source with settings is fetched through a Connector built from its
section with them merged in; the run then removes none of that Source's
Records (`Pipeline.run(connectors=...)`).

The page never shows a section's values: `${VAR}`s in them are already resolved.
"""

from __future__ import annotations

import asyncio
import logging
import time
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any, Union, get_args, get_origin

import yaml

from libai import ConfigError, Connector, Pipeline, build_connector, connector_config_model

logger = logging.getLogger(__name__)

#: Settings that would make a narrowed Connector another Source, or another kind of one.
UNCHANGEABLE = ("type", "name")

#: Settings that say where a Source is, not which of its Records to fetch: YAML only.
CONNECTION = ("base_url",)


class ChoiceCache:
    """The values each Source's settings take, asked of it once and kept.

    They change rarely (a catalog's countries), and asking costs a request,
    so the first page that needs them asks and later ones reuse the answer.
    A Source that fails or is slow to answer gets typed inputs for now and is
    asked again `retry_after` seconds later; the page never fails over it.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        *,
        timeout: float = 15.0,
        retry_after: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._pipeline = pipeline
        self._timeout = timeout
        self._retry_after = retry_after
        self._clock = clock
        self._kept: dict[str, Mapping[str, Sequence[str]]] = {}
        self._failed_at: dict[str, float] = {}

    async def of(self, source: str) -> Mapping[str, Sequence[str]]:
        """Source `source`'s choices; empty if it has none or cannot say just now."""
        if source in self._kept:
            return self._kept[source]
        failed = self._failed_at.get(source)
        if failed is not None and self._clock() - failed < self._retry_after:
            return {}
        try:
            found = await asyncio.wait_for(
                self._pipeline.setting_choices(source), timeout=self._timeout
            )
        except Exception:  # a page that offers typed inputs beats one that fails
            logger.warning("Could not ask Source %s for its choices", source, exc_info=True)
            self._failed_at[source] = self._clock()
            return {}
        self._kept[source] = found
        return found

    def forget(self, source: str) -> None:
        """Ask Source `source` again next time: its settings changed, or it is gone."""
        self._kept.pop(source, None)
        self._failed_at.pop(source, None)


class RunRequestError(ValueError):
    """The form asks for a run that cannot start: no Source chosen, or a setting refused."""


@dataclass(frozen=True)
class NarrowingField:
    """One input of a Source's card: a setting its Connector's config declares."""

    source: str
    setting: str
    #: The HTML input type: text, number or date; select when it has choices.
    input: str
    #: A comma-separated list in the input, a YAML list in the section.
    many: bool = False
    required: bool = False
    #: Shown on the card itself: a filter, unset unless configured. Others wait under "More".
    primary: bool = False
    #: The values the Source says the setting takes, the most common first: chosen from
    #: a list, not typed. Empty: typed.
    choices: tuple[str, ...] = ()

    #: How many of the most common choices are offered above the rest.
    COMMON = 10

    @property
    def common(self) -> tuple[str, ...]:
        """The most common choices, offered first."""
        return self.choices[: self.COMMON] if len(self.choices) > self.COMMON else ()

    @property
    def alphabetical(self) -> list[str]:
        """Every choice, A to Z, so a long list can be scanned (or jumped by typing)."""
        return sorted(self.choices, key=str.casefold)

    @property
    def form_name(self) -> str:
        return f"set.{self.source}.{self.setting}"

    @property
    def label(self) -> str:
        return self.setting.replace("_", " ").capitalize()

    @property
    def placeholder(self) -> str:
        return "as configured" + (", comma-separated" if self.many else "")

    def value(self, text: str) -> object:
        """What `text`, typed into the input, sets the setting to; the config model checks it."""
        if self.many:
            return [part.strip() for part in text.split(",") if part.strip()]
        return text


def narrowing_fields(
    source: str,
    section: Mapping[str, Any],
    choices: Mapping[str, Sequence[str]] | None = None,
) -> list[NarrowingField]:
    """An input for each setting the config class of Source `source`'s type declares.

    `section` is the Source's `sources:` section; `choices`, the values its
    Connector says some settings take (`Pipeline.setting_choices`), which
    turn those inputs into lists to choose from. Settings the class inherits
    (how requests are paced and retried, say), the unchangeable ones and
    where the Source is are left to the YAML box.
    """
    model = connector_config_model(str(section.get("type")))
    if model is None:
        return []
    inherited = {name for base in model.__mro__[1:] for name in getattr(base, "model_fields", {})}
    fields: list[NarrowingField] = []
    for name, info in model.model_fields.items():
        if name in inherited or name in UNCHANGEABLE or name in CONNECTION:
            continue
        kind, many = _kind(info.annotation)
        required = info.is_required()
        primary = not required and info.default is None and not many
        options = tuple((choices or {}).get(name, ()))
        fields.append(
            NarrowingField(
                source,
                name,
                "select" if options and not many else kind,
                many=many,
                required=required,
                primary=primary,
                choices=options if not many else (),
            )
        )
    return fields


def _kind(annotation: Any) -> tuple[str, bool]:
    """The input type for a setting's annotation, and whether it holds a list."""
    while True:
        origin = get_origin(annotation)
        if origin is Annotated:
            annotation = get_args(annotation)[0]
        elif origin in (Union, types.UnionType):
            rest = [arg for arg in get_args(annotation) if arg is not type(None)]
            if len(rest) != 1:
                return "text", False
            annotation = rest[0]
        elif origin in (list, tuple, set, frozenset):
            return "text", True
        else:
            break
    if annotation is date:
        return "date", False
    numeric = isinstance(annotation, type) and issubclass(annotation, int | float)
    return ("number" if numeric and annotation is not bool else "text"), False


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
    only = [name for name in form.get("only", []) if name]
    names = list(dict.fromkeys(only[:1] or form.get("source", [])))
    if not names:
        raise RunRequestError("Choose at least one Source to run")
    unknown = [name for name in names if name not in own]
    if unknown:
        raise RunRequestError(f"No Source {', '.join(unknown)} is configured")
    connectors: list[Connector] = []
    for name in names:
        settings = _settings(name, form, sections.get(name))
        if not settings:
            connectors.append(own[name])
        elif name not in sections:
            raise RunRequestError(f"Source {name} cannot be narrowed: its section is not known")
        else:
            connectors.append(_narrowed(name, sections[name], settings))
    if set(names) == set(own) and all(c is own[c.source] for c in connectors):
        return None
    return connectors


def _settings(
    name: str, form: Mapping[str, Sequence[str]], section: Mapping[str, Any] | None
) -> dict[str, Any]:
    """The settings the form changes for Source `name`: its inputs, then its YAML."""
    text = "".join(form.get(f"settings.{name}", []))
    written: dict[str, Any] = {}
    if text.strip():
        try:
            loaded = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise RunRequestError(f"Source {name}: settings are not YAML: {exc}") from exc
        if not isinstance(loaded, dict):
            raise RunRequestError(f"Source {name}: write settings as `key: value` lines")
        written = loaded
    typed: dict[str, Any] = {}
    for field in narrowing_fields(name, section) if section is not None else []:
        entered = "".join(form.get(field.form_name, [])).strip()
        if entered:
            typed[field.setting] = field.value(entered)
    twice = sorted(typed.keys() & written.keys())
    if twice:
        raise RunRequestError(f"Source {name}: {', '.join(twice)} set both in a field and in YAML")
    return {**written, **typed}


def _narrowed(name: str, section: Mapping[str, Any], settings: Mapping[str, Any]) -> Connector:
    """The Connector `section` describes, with `settings` changed."""
    fixed = [key for key in UNCHANGEABLE if key in settings]
    if fixed:
        raise RunRequestError(f"Source {name}: {', '.join(fixed)} cannot be changed for one run")
    try:
        return build_connector({**section, **settings})
    except ConfigError as exc:
        raise RunRequestError(f"Source {name}: {exc}") from exc
