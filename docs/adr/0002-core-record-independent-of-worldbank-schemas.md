# Core Record is independent of World Bank metadata schemas

The core `Record` model carries only source-agnostic fields: source, source id, content reference, a metadata dict and provenance. World Bank connectors also fill a typed `metadataschemas` model (`DocumentSchema`, `TimeseriesSchema`, and so on) and attach it as `schema_metadata`. The core must stay usable for SQL tables and plain files, and no dependency may run from the core to one specific domain. World Bank fidelity is still kept, in the connector layer where it belongs.

## Considered Options

- **Make `metadataschemas` models the core Record**: the richest typing, but every non-World Bank source would have to pretend to be a World Bank document, and the core would follow the release cycle of another team's schema package.
