# Ingestion Runs are kept as their events, in the StateStore

An Ingestion Run reports what it does as typed events (RunStarted, StageStarted, RecordSkipped, ChunksIndexed, RecordRemoved, RecordFailed, RunFinished). The StateStore keeps every event, in order, through three Protocol methods: `add_event`, `runs` and `events(run_id)`. It stores events as they are and does not summarise them. A Run Report (`RunReport.from_events`) is rebuilt from the events whenever someone asks for one. This widens ADR 0004: besides each Record's state, the StateStore now also holds the history of runs.

Failed Records are kept the same way: as `RecordFailed` events, each with its stage and reason. No new Record status was added. A Failed Record is retried on the next run anyway: a new Record has no state, a changed one still has its old Fingerprint stored, and one a Sink failed on stays `pending`.

## Considered Options

- **A separate run store** (its own Protocol and config section): run history would be kept apart from Record state. But every deployment would then configure and run a second store, and that store must last exactly as long as the StateStore does. Both are local SQLite now and Postgres later.
- **Store one summary row per run**: queries are cheaper, but the details are gone. You could no longer tell which Records failed and why. Events can be added later without changing the store, and the server's live view (ticket 22) replays the same events.
- **A `failed` Record status**: the StateStore would answer "which Records failed?" directly. But a status means deciding when to clear it, and it would collide with `pending`, which already marks a Record whose Sink write failed. Retrying failed Records (ticket 17) can read the latest run's `RecordFailed` events instead.

## Consequences

- Every StateStore must implement the three event methods. The contract suite checks that events come back in order and per run, with every field, and that runs are listed oldest first.
- The event table only grows. Nothing prunes old runs yet. `StageStarted` (one per stage a Record enters, added for the live Run view of ticket 22) is kept too, so a processed Record leaves about six events rather than one.
- An observer, the StateStore included, can stop a run by raising. The run still sends `RunFinished` to every recipient that will take it, so a kept run is marked `aborted` instead of looking as if its process died.
- A Record that was ingested once and later fails (an edit that broke the file, say) keeps its old Chunks in the Sinks until a later run succeeds. That is the price of never patching a Record halfway.
