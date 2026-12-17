"""Sources added, changed and removed from the UI, and written back to libai.yaml.

Each Source is one `sources:` section of the config file. Its form has one
input per setting its Connector's config declares, worked out from the config
model (`source_fields`), so the server needs to know no Connector type. The
form shows and saves the section as written, `${VAR}`s and all: a secret
referenced from the environment stays there.

A change is checked by building every Connector it leaves (each section's
`${VAR}`s resolved), then handed to the open Pipeline (`replace_connectors`),
and only then written to the file, comments and all (ruamel.yaml). A Source
removed keeps its Records in the Sinks until they are deleted some other way.
"""

from __future__ import annotations

import io
import logging
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Union, get_args, get_origin

import yaml
from pydantic import BaseModel
from pydantic_core import PydanticUndefined
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq

from libai import (
    ConfigError,
    Connector,
    Pipeline,
    build_connector,
    connector_config_model,
    connector_types,
    resolve_env,
)
from libai_server.starting import ChoiceCache

logger = logging.getLogger(__name__)


#: Words a label spells in capitals.
_ACRONYMS = {"url": "URL", "urls": "URLs", "mime": "MIME", "id": "ID", "ids": "IDs"}


class SourceEditError(ValueError):
    """A Source cannot be added, changed or removed as the form asks; the page says why."""


@dataclass(frozen=True)
class SourceField:
    """One input of a Source's form: a setting its Connector's config declares."""

    setting: str
    #: text, number, date, checkbox, lines (a list, one item a line) or yaml (anything else).
    input: str
    required: bool
    #: Shown at once: the Connector's own settings. Others (pacing, retries) wait under "More".
    primary: bool
    #: The default, as the input shows it; empty if there is none.
    default: str
    #: The value the section holds, as the input shows it; empty if it is not set.
    value: str
    #: A checkbox's state: the section's value, else the default.
    checked: bool = False

    @property
    def form_name(self) -> str:
        return f"field.{self.setting}"

    @property
    def label(self) -> str:
        words = self.setting.replace("_", " ").capitalize().split()
        return " ".join(_ACRONYMS.get(word.lower(), word) for word in words)

    @property
    def placeholder(self) -> str:
        if self.default:
            return f"default: {self.default}"
        return "required" if self.required else "not set"


def source_fields(type_name: str, section: Mapping[str, Any] | None = None) -> list[SourceField]:
    """An input for each setting of a `type_name` section, filled from `section`, as written."""
    model = connector_config_model(type_name)
    if model is None:
        known = ", ".join(connector_types())
        raise SourceEditError(f"No Source type {type_name!r} (known: {known})")
    section = section or {}
    inherited = {name for base in model.__mro__[1:] for name in getattr(base, "model_fields", {})}
    fields: list[SourceField] = []
    for name, info in model.model_fields.items():
        kind = _input(info.annotation)
        written = section.get(name)
        if isinstance(written, str) and "${" in written and kind in ("number", "date", "checkbox"):
            kind = "text"  # a ${VAR} the environment fills: shown as written
        default = None if info.default is PydanticUndefined else info.default
        fields.append(
            SourceField(
                setting=name,
                input=kind,
                required=info.is_required(),
                primary=name not in inherited,
                default=_shown(default, kind),
                value=_shown(written, kind),
                checked=bool(default if written is None else written),
            )
        )
    fields.sort(key=lambda field: field.setting != "name")  # the name first
    return fields


def section_from_form(type_name: str, form: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """The `sources:` section the form describes: blank inputs left out, so defaults apply."""
    section: dict[str, Any] = {"type": type_name}
    for field in source_fields(type_name):
        entered = form.get(field.form_name, [])
        if field.input == "checkbox":
            # A hidden "false" comes first, the box's "true" after it when ticked.
            ticked = bool(entered) and entered[-1] == "true"
            if field.default.lower() != str(ticked).lower():
                section[field.setting] = ticked
            continue
        text = "".join(entered).strip()
        if text:
            section[field.setting] = _parsed(field, text)
    return section


def _parsed(field: SourceField, text: str) -> object:
    """What `text`, typed into the input of `field`, sets the setting to in the section."""
    if "${" in text:
        return text
    if field.input == "lines":
        return [line.strip() for line in text.splitlines() if line.strip()]
    if field.input == "number":
        for number in (int, float):
            try:
                return number(text)
            except ValueError:
                pass
        return text  # the config model says what is wrong with it
    if field.input == "date":
        try:
            return date.fromisoformat(text)
        except ValueError:
            return text
    if field.input == "yaml":
        try:
            return yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise SourceEditError(f"{field.label} is not YAML: {exc}") from exc
    return text


def _input(annotation: Any) -> str:
    """The input for a setting's annotation."""
    while True:
        origin = get_origin(annotation)
        if origin is Annotated:
            annotation = get_args(annotation)[0]
        elif origin in (Union, types.UnionType):
            rest = [arg for arg in get_args(annotation) if arg is not type(None)]
            if len(rest) != 1:
                return "text"
            annotation = rest[0]
        elif origin in (list, tuple, set, frozenset):
            inner = get_args(annotation)
            return "lines" if inner and inner[0] in (str, int, float) else "yaml"
        elif origin is not None:
            return "yaml"  # a dict, say
        else:
            break
    if annotation is bool:
        return "checkbox"
    if annotation is date:
        return "date"
    if isinstance(annotation, type) and issubclass(annotation, int | float):
        return "number"
    if isinstance(annotation, type) and issubclass(annotation, BaseModel | dict):
        return "yaml"
    return "text"


def _shown(value: object, kind: str) -> str:
    """`value` as an input of `kind` shows it."""
    if value is None:
        return ""
    if kind == "lines" and isinstance(value, list | tuple):
        return "\n".join(str(item) for item in value)
    if kind == "yaml" and not isinstance(value, str):
        return yaml.safe_dump(_plain(value), sort_keys=False).strip()
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def source_name(section: Mapping[str, Any]) -> str:
    """The Source name of a section: its `name`, else its type's default name."""
    if section.get("name"):
        return str(section["name"])
    model = connector_config_model(str(section.get("type")))
    default = None if model is None else model.model_fields.get("name")
    if default is None or default.default is PydanticUndefined:
        raise SourceEditError(f"A {section.get('type')} Source needs a name")
    return str(default.default)


class SourcesFile:
    """The `sources:` list of a YAML config file, read and written with its comments kept."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._yaml = YAML()
        self._yaml.preserve_quotes = True
        self._yaml.width = 4096  # long lines stay one line
        self._yaml.indent(mapping=2, sequence=4, offset=2)

    def sections(self) -> list[dict[str, Any]]:
        """Each `sources:` section as written: `${VAR}`s unresolved."""
        return [_plain(section) for section in self._load()["sources"]]

    def rewritten(self, sections: Sequence[Mapping[str, Any]]) -> str:
        """The file's text with `sources:` holding `sections`, in order.

        A section kept (by name) is changed in place, key by key, so the
        comments in and around it stay; one added goes at the end.
        """
        document = self._load()
        written: CommentedSeq = document["sources"]
        by_name = {source_name(section): section for section in written}
        for index in reversed(range(len(written))):
            if source_name(written[index]) not in {source_name(s) for s in sections}:
                del written[index]
        for section in sections:
            existing = by_name.get(source_name(section))
            if existing is None:
                written.append(CommentedMap(section))
                continue
            for key in [key for key in existing if key not in section]:
                del existing[key]
            for key, value in section.items():
                if key not in existing or _plain(existing[key]) != value:
                    existing[key] = value
        order = {source_name(section): place for place, section in enumerate(sections)}
        written.sort(key=lambda section: order[source_name(section)])
        text = io.StringIO()
        self._yaml.dump(document, text)
        return text.getvalue()

    def write(self, text: str) -> None:
        """Replace the file with `text`, all at once: a reader never sees half of it."""
        partial = self.path.with_name(self.path.name + ".saving")
        partial.write_text(text, encoding="utf-8", newline="")
        partial.replace(self.path)

    def _load(self) -> Any:
        try:
            document = self._yaml.load(self.path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise SourceEditError(f"Cannot read {self.path}: {exc}") from exc
        if not isinstance(document, CommentedMap) or not isinstance(
            document.get("sources"), CommentedSeq
        ):
            raise SourceEditError(f"{self.path} has no `sources:` list")
        return document


def _plain(value: Any) -> Any:
    """ruamel's commented mappings and lists, and its scalar types, as plain Python values."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    for kind in (bool, int, float, str):
        if isinstance(value, kind):
            return kind(value)
    return value


class SourceEditor:
    """Adds, changes and removes the Sources of an open Pipeline, and of its config file.

    `sections` maps each Source to its section with `${VAR}`s resolved, as the
    run form narrows it; the editor keeps it up to date. Without a `file`
    there is nothing to write to, and every change is refused.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        sections: dict[str, Mapping[str, Any]],
        file: SourcesFile | None,
        choices: ChoiceCache,
    ) -> None:
        self.pipeline = pipeline
        self.sections = sections
        self.file = file
        self._choices = choices

    @property
    def editable(self) -> bool:
        return self.file is not None

    def written(self) -> dict[str, dict[str, Any]]:
        """Each Source's section as the file has it (`${VAR}`s unresolved), by Source name."""
        if self.file is None:
            raise SourceEditError("The server was started without a config file to write to")
        sections = self.file.sections()
        names = [source_name(section) for section in sections]
        if names != [connector.source for connector in self.pipeline.connectors]:
            raise SourceEditError(
                f"The sources in {self.file.path} are not the ones the server runs:"
                " the file was changed outside the UI. Restart libai-server to read it again."
            )
        return dict(zip(names, sections, strict=True))

    async def add(self, section: Mapping[str, Any]) -> str:
        written = self.written()
        name = source_name(section)
        if name in written:
            raise SourceEditError(f"There is a Source named {name} already: choose another name")
        await self._save([*written.values(), dict(section)], changed={name})
        return name

    async def change(self, name: str, section: Mapping[str, Any]) -> None:
        written = self.written()
        if name not in written:
            raise SourceEditError(f"No Source {name}")
        if source_name(section) != name:
            # Its Records carry the name: a new name would orphan them all.
            raise SourceEditError("A Source cannot be renamed: add one with the new name instead")
        await self._save(
            [dict(section) if n == name else s for n, s in written.items()], changed={name}
        )

    async def remove(self, name: str) -> None:
        written = self.written()
        if name not in written:
            raise SourceEditError(f"No Source {name}")
        if len(written) == 1:
            raise SourceEditError("The last Source cannot be removed: a Pipeline needs one")
        await self._save([s for n, s in written.items() if n != name], changed={name})

    async def _save(self, sections: list[dict[str, Any]], changed: set[str]) -> None:
        """Check `sections`, hand their Connectors to the Pipeline, then write them to the file."""
        assert self.file is not None, "written() refuses first"
        try:
            resolved = [dict(resolve_env(section)) for section in sections]
        except ConfigError as exc:
            raise SourceEditError(str(exc)) from exc
        current = {connector.source: connector for connector in self.pipeline.connectors}
        connectors: list[Connector] = []
        for section in resolved:
            name = source_name(section)
            if name in current and self.sections.get(name) == section:
                connectors.append(current[name])  # unchanged: kept open as it is
                continue
            try:
                connectors.append(build_connector(section))
            except ConfigError as exc:
                raise SourceEditError(str(exc)) from exc
        text = self.file.rewritten(sections)
        previous = list(self.pipeline.connectors)
        try:
            await self.pipeline.replace_connectors(connectors)
        except (ValueError, RuntimeError) as exc:
            raise SourceEditError(str(exc)) from exc
        except Exception as exc:
            logger.exception("A Source's Connector failed to open")
            message = "A Source's Connector failed to open; the server log says why"
            raise SourceEditError(message) from exc
        try:
            self.file.write(text)
        except OSError as exc:
            await self.pipeline.replace_connectors(previous)
            raise SourceEditError(f"Cannot write {self.file.path}: {exc}") from exc
        self.sections.clear()
        self.sections.update({source_name(section): section for section in resolved})
        for name in changed:
            self._choices.forget(name)
