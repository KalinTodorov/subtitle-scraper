# Sources edited in the UI are written back to the config file

Until now the Sources were whatever `sources:` in `libai.yaml` said when the server started. The UI could narrow one for a single run, but adding a website, or changing a Source for good, meant editing the file and restarting the server. Now the Sources page adds, changes and removes them. Three things had to be decided: where an edited Source is kept, how the running Pipeline learns of it, and what becomes of the Records of a Source that is removed.

- **`libai.yaml` stays the one place a Source is defined, and the UI writes to it.** The page edits a `sources:` section as it is written, `${VAR}`s unresolved, so a secret referenced from the environment never reaches the page or the file. The file is rewritten with ruamel.yaml, which keeps its comments and quoting. A section that is kept is changed key by key, so the comments in and around it stay too. The CLI, `scripts/start.py` and a restarted server read the same file and see the same Sources.
- **The Pipeline swaps its Connectors while it is open: `replace_connectors()`.** The Connectors are opened apart from the other components, each on its own, so the new ones are opened before the dropped ones are closed, and an unchanged one stays open as it is. If one fails to open, nothing changes. It is refused while an Ingestion Run is going on, since that run holds the Connectors it is fetching from. The server checks a change first by building every Connector it leaves, then hands them to the Pipeline, and writes the file only once that has worked.
- **A Source removed keeps its Records.** They stay in the Sinks and the StateStore, but no run fetches or removes them any more. Removing them would mean deleting from every Sink from a click on a form, and a Source taken out by mistake and put back would then have to be ingested again from nothing.

## Considered Options

- **Keep UI-made Sources in the StateStore, apart from the file**: no file to rewrite, but the Sources would then live in two places. The CLI would not see what the UI added, and a config file in version control would no longer describe the deployment.
- **Rebuild the whole Pipeline on every change**: no new Pipeline method, but it reopens every component. That means reloading the embedding and reranking models (seconds, and hundreds of MB) and reconnecting to Postgres and Neo4j, just to add one website. The app's routes would also have to stop holding the Pipeline they were created with.
- **Write the file with PyYAML**: no new dependency, but every comment in `libai.yaml`, including the commented-out examples that are its documentation, would be lost on the first save.
- **Allow renaming a Source**: every Record's key carries its Source's name, so a renamed Source would orphan all its Records and ingest them again under the new name. Adding a Source with the new name says what really happens.

## Consequences

- The server needs to know which file it was started from (`create_app(..., config_path=...)`). Without one the Sources page is read-only.
- If the file is changed by hand while the server runs, its Sources no longer match the running ones, so the page refuses to save and asks for a restart rather than overwrite the edit.
- `connector_types()` and `resolve_env()` are now public, because the server needs both (ADR 0005).
- The `server` extra installs ruamel.yaml.
- A web Source needs a `text/html` route in the extractor router. Adding a Source does not change the extractor, so the Sources page says so.
