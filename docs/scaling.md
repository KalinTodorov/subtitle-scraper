# Scaling LibAI, step by step

This guide explains how to grow LibAI from "runs on my laptop" to "serves many users and
ingests many documents". It is written for someone who has not scaled an app before: each
step says **what the problem is**, **what to do**, and **how to check that it worked**.

Do the steps in order and stop as soon as the app is fast enough. Every step adds things to
run and to pay for. To run the result on AWS, see [deploy-aws.md](deploy-aws.md).

> **Built or not?** Steps 1–3 need only config changes and work with today's code. From step
> 4 on, each step says which code has to be written first.

## Words used in this guide

| Word | Meaning |
|---|---|
| **Process** | One running copy of a program, e.g. one `libai-server`. |
| **Scale up** (vertical) | Give the one machine more CPU or memory. Easiest, but it has a ceiling. |
| **Scale out** (horizontal) | Run more copies of the program on more machines. No ceiling, but the copies must share their data. |
| **Replica** | One of several identical copies, of a program or of a database. |
| **Stateless** | A program that keeps nothing important in its own memory or disk, so any copy can answer any request. Only stateless programs can be scaled out simply. |
| **Load balancer** | Sits in front of the replicas and passes each request to one of them. |
| **Queue** | A list of jobs waiting to be done. One program adds jobs, another takes them. |
| **Worker** | A program that takes jobs from a queue and does them. |
| **Read replica** | A copy of a database that follows the main one and answers reads only. |
| **Connection pool** | A set of open database connections a program reuses, so many requests can use the database at once. |
| **p95 latency** | 95% of requests are faster than this. A better measure of "slow" than the average. |

## How LibAI runs today

```
                ┌──────────── one process: libai-server ─────────────┐
 browser ─────► │ web pages · search · answers                        │
                │ ingestion runs (background task, one at a time)     │ ──► SQLite file
                │ embedding model + reranker model (on this CPU)      │ ──► memory index / Postgres
                │ live run events (in memory)                         │ ──► Neo4j
                └─────────────────────────────────────────────────────┘
```

Everything happens in one process. That is simple and right for one user. It also means:

- a big ingestion run uses the same CPU as searches, so searches get slow while it runs;
- if the process restarts, a running ingestion stops;
- you cannot start a second copy: the SQLite file and the live run's events are inside the
  first one, where the second copy cannot see them.

The steps below fix these one at a time.

---

## Step 1: Measure first

Don't guess what is slow; measure it, so you know which step to take and can see whether it
helped.

**What to do:**

1. Time ingestion at different concurrency levels:
   ```sh
   uv run python benchmarks/concurrency.py benchmarks/documents.yaml 1 4 8
   ```
2. Load-test search with a tool like [`hey`](https://github.com/rakyll/hey): 200 requests,
   20 at a time:
   ```sh
   hey -n 200 -c 20 "http://127.0.0.1:8000/search?q=road+maintenance"
   ```
   Note the p95 latency (`95% in ... secs`).
3. Watch CPU and memory while it runs (Task Manager, `htop`, or `docker stats`).

**Write down:** search p95, documents per minute during ingestion, CPU %, memory. Measure
again after every step.

**When to go on:** search p95 above about 1 second, CPU above about 70% for long periods, or
an ingestion run that does not finish in the time you have for it.

## Step 2: Get more from one machine

The cheapest fixes. No new services.

**What to do:**

1. **Process several documents at once.** In `libai.yaml`:
   ```yaml
   concurrency: 4
   ```
   This helps when documents wait on downloads. Try 4 and 8, and measure again.
2. **Move the heaviest work off the CPU.** Embedding is the slowest stage. Either use a
   hosted model:
   ```yaml
   embedder:
     type: openai
     api_key: ${OPENAI_API_KEY}
     model: text-embedding-3-small
   ```
   (it cannot count tokens, so use the `fixed` chunker), or run the local model on a machine
   with a GPU.
3. **Scale up.** Give the machine more CPU and memory. Boring, but often enough.

**Check:** ingestion documents per minute went up; search p95 went down.

## Step 3: Move all data out of the process

Before there can be two copies of anything, all the data must live in shared databases, not in
files next to the program or in its memory.

**What to do:** start the databases (`docker compose up -d`) and switch `libai.yaml` from the
local defaults to Postgres:

```yaml
sinks:
  - type: pgvector                # instead of `memory` (which keeps the whole index in RAM)
    dsn: ${PG_DSN}
    table: libai_chunks
state:
  type: postgres                  # instead of `sqlite` (a file only this machine can see)
  dsn: ${PG_DSN}
  prefix: libai
```

and in `.env`:

```
PG_DSN=postgresql://libai:libai@localhost:5432/libai
```

Then ingest again (`uv run libai ingest`) to fill the new index.

**Check:** stop the server, start it again: the run history and search results are all still
there. Two `libai search` commands from two terminals give the same results.

**Why it matters:** from now on, the program itself keeps nothing that matters. That is what
makes the next steps possible.

## Step 4: Split the web server from the ingestion worker

**The problem:** a long ingestion run and the search page share one process. Ingestion slows
searches down, and restarting the web server kills a run.

**The idea:** run the same code as two different programs.

```
 browser ──► web (libai-server) ──► "please run source X" ──► queue ──► worker (Pipeline)
              │                                                           │
              └──────── reads results ◄──── Postgres ◄──── writes ────────┘
```

- **web** only serves pages, search and answers. When you press "Start run", it puts a job
  on a queue and returns.
- **worker** waits for jobs, runs `pipeline.run(...)` or `pipeline.retry(...)`, and writes
  everything to Postgres, as ingestion does today.

**What to build (new code, all in `libai_server` or a new small package; the library stays
as it is):**

1. **A queue.** The simplest one is a table in the Postgres you already have, so there is
   nothing new to run:
   ```sql
   CREATE TABLE libai_job (
       id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
       kind       text NOT NULL,          -- 'run' or 'retry'
       payload    json NOT NULL,          -- which Sources, or which run to retry
       status     text NOT NULL DEFAULT 'waiting',   -- waiting, running, done, failed
       created_at timestamptz NOT NULL DEFAULT now()
   );
   ```
   A worker takes the next job like this. `FOR UPDATE SKIP LOCKED` means two workers never
   take the same job:
   ```sql
   UPDATE libai_job SET status = 'running'
   WHERE id = (SELECT id FROM libai_job WHERE status = 'waiting'
               ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED)
   RETURNING id, kind, payload;
   ```
   Later, on AWS, the same role is played by SQS ([deploy-aws.md](deploy-aws.md)).

2. **The worker program**, roughly:
   ```python
   async def main() -> None:
       config = load_config("libai.yaml")
       async with build_pipeline(config) as pipeline:
           while True:
               job = await take_next_job()          # the UPDATE ... SKIP LOCKED above
               if job is None:
                   await asyncio.sleep(2)           # nothing to do; look again soon
                   continue
               try:
                   if job.kind == "run":
                       await pipeline.run(connectors=pick(pipeline, job.payload))
                   else:
                       await pipeline.retry(job.payload["run_id"])
                   await mark(job, "done")
               except Exception:
                   await mark(job, "failed")
   ```

3. **Change the web server in three places** (all of them assume one process today):
   - **Starting a run.** `Runner.start` (`libai_server/live.py`) starts a background task.
     Make it insert a row into `libai_job` instead.
   - **"Only one run at a time".** Today an in-memory flag says a run is going. With several
     processes, ask the database instead: a job with `status = 'running'` means busy.
   - **The live Run view.** Today it reads events from a `LiveRun` object in memory, which the
     web server no longer has. But every event is already saved in the StateStore while the
     run goes (ADR 0007), and past runs are already shown from there. So make the page's
     event stream (SSE) ask the StateStore for new events every second or so.

4. **Run both** from the same Docker image, with different commands:
   ```yaml
   # docker-compose.yml, next to postgres and neo4j
   web:
     image: libai
     command: libai-server -c /config/libai.yaml --host 0.0.0.0
     ports: ["8000:8000"]
   worker:
     image: libai
     command: libai-worker -c /config/libai.yaml
   ```

**Check:** start a big run, and while it runs, load-test search as in step 1. Search p95
should stay as it was without a run. Restart `web` during a run: the run goes on, and the
Run view picks up where it was.

## Step 5: Run several copies of the web server

**The problem:** more people search than one web process can handle.

**What to do:** after step 4, the web server is stateless, so you can just start more of it
and put a load balancer in front.

1. Start 3 copies:
   ```sh
   docker compose up -d --scale web=3
   ```
   (remove the fixed `ports:` from `web` first, or the copies fight over port 8000).
2. Put a load balancer in front. Locally, nginx:
   ```nginx
   upstream libai { server web:8000; }     # Docker's DNS gives all 3 copies
   server {
       listen 80;
       location / {
           proxy_pass http://libai;
           proxy_buffering off;            # the Run view streams events (SSE)
           proxy_read_timeout 300s;        # keep those streams open
       }
   }
   ```
   On AWS, the Application Load Balancer does this job.
3. Give each copy a way to say it is healthy, so the load balancer skips broken ones: a
   `/healthz` route in `libai_server/app.py` that returns 200.

**Check:** the load test from step 1 with 3 copies handles about 3 times the requests per
second at the same p95. Stop one copy: the site keeps working.

**Watch out:** each web copy that uses a local model loads it into its own memory (about
470 MB per model). That's what step 6 fixes.

## Step 6: Move the AI models to their own service

**The problem:** every web copy and every worker loads the embedding model and the reranker,
and runs them on CPU.

**What to do,** one of:

- **Hosted API** (simplest): `embedder: {type: openai}`. No model to run at all. You pay per
  token, and the texts are sent to the provider.
- **Your own model service**: one service on a machine with a GPU that only embeds and
  reranks, for example Hugging Face Text Embeddings Inference. Everything else calls it over
  HTTP. In LibAI that's a new `Embedder` and a new `Reranker` class that make HTTP calls.
  They must pass the existing contract tests (`EmbedderContract`, `RerankerContract` in
  `libai.testing`).

**One rule:** everyone must use **the same model**. Vectors from two different models can't
be compared, so the library refuses to mix them (`EmbedderMismatchError`, ADR 0003). To change
the model: ingest into a new `table:` with the new model, then switch the web servers to it.

**Check:** memory per web copy drops by the model's size; ingestion goes faster with a GPU.

## Step 7: Scale the database

Now the database is the one thing everyone shares, so it is usually the next bottleneck.
Do these in order.

### 7a. Use a connection pool

**The problem:** the pgvector Sink and the Postgres StateStore each open **one** connection
and let one call through at a time (an `asyncio.Lock`). Twenty searches at once wait in line
for that one connection.

**What to do (code):** give them a pool from `psycopg_pool`: open, say, 10 connections at
start, and let each call borrow one:

```python
from psycopg_pool import ConnectionPool

self._pool = ConnectionPool(dsn, min_size=2, max_size=10, kwargs={"autocommit": True})
...
with self._pool.connection() as connection:
    rows = connection.execute(query, params).fetchall()
```

Mind the total: 5 web copies × 10 connections = 50. Postgres allows 100 by default. Past
that, put PgBouncer (or RDS Proxy on AWS) in front of the database.

**Check:** search p95 under the step-1 load test goes down.

### 7b. Check the indexes

The pgvector Sink already creates the indexes it needs: HNSW for vector search and GIN for
keyword search. HNSW is approximate: very fast, and almost always finds the same results as
an exact search. If results look worse on a big table, raise `hnsw.ef_search` (default 40).

To see whether a query uses an index, put `EXPLAIN ANALYZE` in front of it in `psql`.

### 7c. Add read replicas

**The idea:** searches only read; ingestion writes. Let a copy of the database take the
reads, so searches and ingestion don't compete.

```
 worker ──writes──► primary DB ──copies every change──► read replica ◄──reads── web
```

**What to do:**

1. Create a replica. On AWS Aurora you click "Add reader" and get a **reader endpoint**; RDS
   has "Create read replica". (Self-hosted Postgres uses streaming replication: the replica
   is started from a copy of the primary, made with `pg_basebackup`, and then keeps
   receiving its changes. Managed databases do this for you, which is why they're
   worth it here.)
2. Give the two programs two different connection strings:
   - worker: `PG_DSN` = the primary (it writes).
   - web: the pgvector Sink's `dsn` = the replica (search only reads).
     The StateStore and the job queue stay on the primary, because web writes jobs.
3. **Code to change first:** when the pgvector Sink opens, it runs `CREATE TABLE IF NOT
   EXISTS` and similar, and a replica refuses any of those, even when the table exists. The
   Sink needs a read-only option that skips them.

**Know about replication lag:** the replica is a little behind the primary (usually less than
a second). A document that was just ingested may show up in search a moment later. For
LibAI that's fine.

**Check:** primary CPU drops during a search load test; replica CPU rises.

### 7d. Bigger steps, only if needed

- **Partition** the chunks table by Source, so a search filtered by Source reads only part
  of it.
- Move the **StateStore to DynamoDB**, which needs no connections or tuning. It's a new
  class that implements the `StateStore` Protocol
  ([deploy-aws.md](deploy-aws.md#dynamodb-as-the-statestore)).
- **Neo4j** can get read replicas too (Neo4j Enterprise/AuraDB); the graph is written only by
  ingestion.

## Step 8: Split one big run over many workers

After step 4, one run still happens on one worker. If one Source has tens of thousands of
documents, that worker is the limit. This is the most advanced step: do it last.

**The idea:** make one job per **document**, not per run:

```
coordinator:  list the Source's documents ──► one job per document
workers (N):  each takes a job ──► extract → chunk → embed → store
coordinator:  once all are done ──► remove documents gone from the Source (ADR 0006)
```

**Why it is safe:** each document has a fixed key (source + id). Storing it again replaces
the old copy, and the StateStore skips documents that haven't changed. So if a job runs
twice by mistake, nothing breaks; it was just work done twice.

**What changes (code):**

- Events from many workers arrive in no single order. Give each event a time-ordered id
  (a ULID) and sort by it in the Run view.
- Something must know when the last document is done, before removals can start: a counter
  in the database that each worker counts down, or AWS Step Functions.
- The run summary is built from the stored events instead of in memory.

## Step 9: Answers

Answers come from an LLM through OpenRouter, so the limit there is the provider, not LibAI.

- **Timeouts and retries:** free models are often rate-limited. Retry a few times with
  growing waits (1 s, 2 s, 4 s).
- **Cache:** the same question over the same passages gives the same prompt. Keep answers
  for a while, keyed by (question, model, passage ids).
- **Stream:** send the answer to the browser word by word, so people see it start at once.
- **Limit:** each answer costs money. Allow only so many per user per minute (nginx
  `limit_req`, or AWS WAF).

---

## Checklist

| # | Step | Fixes | Needs new code? |
|---|---|---|---|
| 1 | Measure | knowing what to fix | no |
| 2 | Concurrency, hosted model, bigger machine | slow ingestion, high CPU | no |
| 3 | Postgres for state and vectors | data stuck in one process | no (config) |
| 4 | Split web and worker, with a queue | ingestion slowing search | yes: queue, worker, 3 server changes |
| 5 | Several web copies + load balancer | too many users for one copy | a `/healthz` route |
| 6 | Models as their own service | memory, no GPU | an HTTP Embedder and Reranker, or none (hosted) |
| 7a | Connection pool | searches waiting for the DB | yes, in the Sink and StateStore |
| 7c | Read replicas | reads and writes competing | read-only option for the Sink |
| 8 | One job per document | one huge run too slow | yes, the largest change |
| 9 | Answer caching, limits | LLM cost and rate limits | yes, in `libai_server` |

For LibAI as a learning project, steps 1–3 will be enough for real use. Steps 4 and 5 are
the best ones to build next for learning: they show why "stateless" matters, and what in the
current server would have to change.
