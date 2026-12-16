# Deploying LibAI on AWS

How to run LibAI on AWS as a few services: an Application Load Balancer in front, the
services on EKS (Kubernetes), DynamoDB for the StateStore, Aurora PostgreSQL with pgvector
for the vectors, and SQS for ingestion jobs.

Why each piece is split out, and in what order, is in [scaling.md](scaling.md). This page
is the "how".

![LibAI on AWS: ALB → EKS (web, ingest-worker, models) → DynamoDB, SQS, Aurora pgvector, Neo4j, S3](images/aws-architecture.svg)

> **What exists and what doesn't.** Phase 1 below deploys the code as it is today. Phase 2
> (the worker, the queue, DynamoDB) needs new code first: a DynamoDB StateStore, a worker
> entry point, and the web server sending runs to a queue. Each is described here and in
> [scaling.md](scaling.md). There is also no Dockerfile in the repo yet; one is below.

## The pieces

| AWS service | Role | LibAI part |
|---|---|---|
| Route 53 + ACM | DNS name and HTTPS certificate | |
| Application Load Balancer | HTTPS in, spreads requests over web pods | |
| EKS | runs the containers | |
| ↳ `web` Deployment | pages, search, answers | `libai-server` (`libai_server`) |
| ↳ `ingest-worker` Deployment | runs Ingestion Runs from the queue | `Pipeline.run` / `Pipeline.retry` |
| ↳ `models` Deployment (optional) | embedding and reranking on GPU | an HTTP `Embedder` and `Reranker` |
| DynamoDB | record state, run events, the run lock | a `StateStore` |
| SQS (+ dead-letter queue) | ingestion jobs | the `Runner`, moved out of the web process |
| Aurora PostgreSQL + pgvector | Chunks, vectors, keyword search | the `pgvector` Sink |
| Neo4j (AuraDB, or a StatefulSet on EKS) | the graph | the `neo4j` Sink |
| S3 | downloaded PDFs, backups | |
| ECR | container images | |
| Secrets Manager | `OPENROUTER_API_KEY`, `PG_DSN`, `NEO4J_PASSWORD`, ... | the `${VAR}` values in `libai.yaml` |
| CloudWatch | logs, metrics, alarms | |
| NAT Gateway | outbound internet for pods | World Bank APIs, OpenRouter, Hugging Face |

### Why DynamoDB holds the state but not the vectors

DynamoDB is a key-value store. It is very good at "get the state of this Record" and "list
this run's events", which is all the `StateStore` Protocol asks for. It cannot do
nearest-neighbour vector search or full-text ranking, which is what the Sinks need. So the
vectors stay in Postgres with pgvector, where the `pgvector` Sink already does semantic and
keyword search. (Amazon OpenSearch is the alternative for vectors at very large sizes; it
would be a new Sink.)

The state is split from the Sinks on purpose (ADR 0004), so each can sit in the store that
suits it.

## DynamoDB as the StateStore

One table, `libai-state`, with a partition key `pk` and a sort key `sk` (both strings).
Each method of the `StateStore` Protocol maps to one key pattern:

| Item | `pk` | `sk` | Other attributes |
|---|---|---|---|
| a Record's state | `SOURCE#{source}` | `RECORD#{source_id}` | `fingerprint`, `content_hash`, `status`, `record` (JSON) |
| one run event | `RUN#{run_id}` | `EVENT#{ulid}` | `event` (JSON) |
| a run, for the list of runs | `RUNS` | `{first event time}#{run_id}` | |
| the one-run-at-a-time lock | `LOCK` | `ingest` | `run_id`, `expires_at` (TTL) |

| Protocol method | DynamoDB call |
|---|---|
| `get(key)` | `GetItem` on `SOURCE#…` / `RECORD#…` |
| `put(state)` | `PutItem` (replaces the item, like the Postgres upsert) |
| `keys(source)` | `Query` on `pk = SOURCE#{source}` |
| `delete(key)` | `DeleteItem` |
| `add_event(event)` | `PutItem` on `RUN#…` with a ULID sort key; for a run's first event, also put the `RUNS` item |
| `runs()` | `Query` on `pk = RUNS`, ascending, so oldest first |
| `events(run_id)` | `Query` on `pk = RUN#{run_id}`, ascending, so in the order added |

Notes:

- **Order of events.** Postgres uses an identity column for order. In DynamoDB the sort key
  gives the order, so it must be increasing: a ULID (time first, then random) works, and also
  works when several workers write events of the same run.
- **Item size.** An item holds at most 400 KB. A Record's metadata is small, but if one ever
  is not, store the Record JSON in S3 and keep its S3 key in the item.
- **The lock.** `PutItem` with `ConditionExpression: attribute_not_exists(pk) OR expires_at < :now`.
  If it fails, a run is in progress (`RunInProgress`). The worker refreshes `expires_at`
  while it runs, and deletes the item at the end. The TTL clears the lock if a worker dies.
- **Testing.** The new class must pass `StateStoreContract` from `libai.testing`, run against
  DynamoDB Local in Docker, the same way the Postgres store is tested.
- **Capacity.** On-demand mode; the traffic is a few writes per Record and is bursty.

Create it:

```sh
aws dynamodb create-table \
  --table-name libai-state \
  --attribute-definitions AttributeName=pk,AttributeType=S AttributeName=sk,AttributeType=S \
  --key-schema AttributeName=pk,KeyType=HASH AttributeName=sk,KeyType=RANGE \
  --billing-mode PAY_PER_REQUEST

aws dynamodb update-time-to-live --table-name libai-state \
  --time-to-live-specification Enabled=true,AttributeName=expires_at
```

## Phase 1: today's code

The smallest deployment that works without new code:

- **web**: one `libai-server` pod (only one: the `Runner` and the live run are in memory).
- **ingestion**: a Kubernetes CronJob running `libai ingest`, plus runs started from the UI.
- **state**: Postgres (`state: {type: postgres}`), in the same Aurora cluster as the vectors.
- **vectors**: the `pgvector` Sink on Aurora. **graph**: the `neo4j` Sink, optional.

### 1. The image

Save as `Dockerfile` at the repo root:

```dockerfile
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

# Dependencies first, so code changes don't reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project \
      --extra server --extra pgvector --extra postgres --extra neo4j --extra worldbank \
      --extra sentence-transformers

COPY src ./src
RUN uv sync --frozen --no-dev \
      --extra server --extra pgvector --extra postgres --extra neo4j --extra worldbank \
      --extra sentence-transformers

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
# The server listens on 127.0.0.1 by default; in a container it must be 0.0.0.0.
CMD ["libai-server", "-c", "/config/libai.yaml", "--host", "0.0.0.0", "--port", "8000"]
```

Check the extra names against `[project.optional-dependencies]` in `pyproject.toml`, and drop
the ones your `libai.yaml` does not use: `sentence-transformers` alone adds PyTorch.

Build and push to ECR:

```sh
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGION=eu-west-1
REPO=$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/libai

aws ecr create-repository --repository-name libai
aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin $REPO
docker build -t $REPO:$(git rev-parse --short HEAD) .
docker push $REPO:$(git rev-parse --short HEAD)
```

### 2. The cluster

With `eksctl` (Terraform or CDK work as well, and are better for anything kept long):

```yaml
# cluster.yaml
apiVersion: eksctl.io/v1alpha5
kind: ClusterConfig
metadata: {name: libai, region: eu-west-1}
vpc:
  nat: {gateway: Single}          # HighlyAvailable = one per AZ, for production
managedNodeGroups:
  - name: general
    instanceType: m6i.large
    minSize: 2
    maxSize: 6
    privateNetworking: true
addons:
  - name: eks-pod-identity-agent
```

```sh
eksctl create cluster -f cluster.yaml
```

Then install the **AWS Load Balancer Controller** (Helm chart `eks/aws-load-balancer-controller`)
so that a Kubernetes `Ingress` creates an ALB.

### 3. The databases

- **Aurora PostgreSQL** (version 16 or 17) in the cluster's VPC, private subnets, with a security
  group that lets the node group reach port 5432. Then, once:
  `CREATE EXTENSION IF NOT EXISTS vector;`
  The Sink and the StateStore create their own tables when they open.
- **Neo4j**: Neo4j AuraDB (managed, reached over the internet), or the official Neo4j Helm
  chart as a StatefulSet on EKS with an EBS volume.
- Put the connection strings in **Secrets Manager**, e.g. a secret `libai/prod` with keys
  `PG_DSN`, `NEO4J_PASSWORD`, `OPENROUTER_API_KEY`.

### 4. Secrets and config in the cluster

`libai.yaml` never holds secrets; it says `${PG_DSN}` and reads the environment. So:

- `libai.yaml` goes in a **ConfigMap**, mounted at `/config/libai.yaml`.
- The secrets become a Kubernetes **Secret** with the same key names, loaded as environment
  variables with `envFrom`. Use the External Secrets Operator to copy them from Secrets
  Manager, so they are not typed into `kubectl`.

```yaml
# libai.yaml in the ConfigMap (the parts that differ from local)
concurrency: 4
embedder: {type: sentence_transformers, model: intfloat/multilingual-e5-small}
sinks:
  - {type: pgvector, dsn: "${PG_DSN}", table: libai_chunks}
state: {type: postgres, dsn: "${PG_DSN}", prefix: libai}
```

### 5. Kubernetes manifests

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: {name: web}
spec:
  replicas: 1                     # phase 1: the live run is in this pod's memory
  strategy: {type: Recreate}      # never two pods at once, for the same reason
  selector: {matchLabels: {app: web}}
  template:
    metadata: {labels: {app: web}}
    spec:
      containers:
        - name: web
          image: ACCOUNT.dkr.ecr.eu-west-1.amazonaws.com/libai:TAG
          ports: [{containerPort: 8000}]
          envFrom: [{secretRef: {name: libai}}]
          volumeMounts: [{name: config, mountPath: /config}]
          resources:
            requests: {cpu: "1", memory: 2Gi}   # a local model needs the memory
            limits: {memory: 3Gi}
          readinessProbe: {httpGet: {path: /search, port: 8000}, periodSeconds: 10}
      volumes: [{name: config, configMap: {name: libai-config}}]
---
apiVersion: v1
kind: Service
metadata: {name: web}
spec:
  selector: {app: web}
  ports: [{port: 80, targetPort: 8000}]
---
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: web
  annotations:
    alb.ingress.kubernetes.io/scheme: internet-facing
    alb.ingress.kubernetes.io/target-type: ip
    alb.ingress.kubernetes.io/listen-ports: '[{"HTTPS":443}]'
    alb.ingress.kubernetes.io/certificate-arn: arn:aws:acm:eu-west-1:ACCOUNT:certificate/ID
    alb.ingress.kubernetes.io/healthcheck-path: /search
    # The Run view streams over Server-Sent Events: keep idle connections open.
    alb.ingress.kubernetes.io/load-balancer-attributes: idle_timeout.timeout_seconds=300
spec:
  ingressClassName: alb
  rules:
    - host: libai.example.com
      http:
        paths:
          - {path: /, pathType: Prefix, backend: {service: {name: web, port: {number: 80}}}}
---
apiVersion: batch/v1
kind: CronJob
metadata: {name: ingest}
spec:
  schedule: "0 3 * * *"           # every night
  concurrencyPolicy: Forbid
  jobTemplate:
    spec:
      backoffLimit: 1
      template:
        spec:
          restartPolicy: Never
          containers:
            - name: ingest
              image: ACCOUNT.dkr.ecr.eu-west-1.amazonaws.com/libai:TAG
              command: ["libai", "ingest", "-c", "/config/libai.yaml"]
              envFrom: [{secretRef: {name: libai}}]
              volumeMounts: [{name: config, mountPath: /config}]
          volumes: [{name: config, configMap: {name: libai-config}}]
```

A note on health checks: `/search` with no query renders the empty form and does not touch
the index much. A dedicated `/healthz` route that returns 200 would be better; it is a
three-line addition to `libai_server/app.py`.

A run started from the UI and the nightly CronJob could overlap; nothing stops that across
two processes in phase 1. Either start runs only one way, or move to phase 2.

## Phase 2: the target design (the diagram)

What changes from phase 1, and the code each change needs (see [scaling.md](scaling.md)
steps 3–7 for the reasons):

1. **DynamoDB StateStore.** Write `DynamoDbStateStore` (with `aioboto3`), register it as
   `state: {type: dynamodb, table: libai-state}`, and pass `StateStoreContract`.
2. **SQS queue + `ingest-worker`.** A small entry point (`libai-worker`) that long-polls SQS,
   reads a job (`{"kind": "run", "sources": [...]}` or `{"kind": "retry", "run_id": ...}`),
   calls `pipeline.run` or `pipeline.retry`, and deletes the message when the run ends. Set the
   queue's visibility timeout longer than a run, or extend it while the run goes on. After
   3 failed receives a message moves to the dead-letter queue.
3. **The web server sends jobs instead of running them.** `Runner.start` puts a message on SQS.
   The one-run-at-a-time check becomes the DynamoDB lock above.
4. **The Run view reads events from DynamoDB**, after the last event id the browser has, instead
   of from a `LiveRun` in memory. Then `web` can have any number of replicas, with no sticky
   sessions.
5. **Scale each part on its own:**
   - `web`: a HorizontalPodAutoscaler on CPU, 2–10 replicas, spread over AZs.
   - `ingest-worker`: KEDA `ScaledObject` with the `aws-sqs-queue` trigger, 0–N replicas, so no
     worker runs when there is nothing to ingest.
   - `models`: a GPU node group (`g5.xlarge`) with a taint, so only the model pods land there;
     or no model service at all and `embedder: {type: openai}`.
6. **IAM per service** with EKS Pod Identity: `web` may read and write the DynamoDB table and
   send to SQS; `ingest-worker` may read and write the table, receive from SQS, and read and
   write S3. Neither gets more.

```yaml
# KEDA: scale the workers on queue depth
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata: {name: ingest-worker}
spec:
  scaleTargetRef: {name: ingest-worker}
  minReplicaCount: 0
  maxReplicaCount: 5
  triggers:
    - type: aws-sqs-queue
      authenticationRef: {name: keda-aws}
      metadata:
        queueURL: https://sqs.eu-west-1.amazonaws.com/ACCOUNT/libai-ingest
        queueLength: "1"          # one run per worker
        awsRegion: eu-west-1
```

## Networking and security

- Pods, Aurora and Neo4j sit in **private subnets**; only the ALB is public.
- **VPC endpoints** for DynamoDB and S3 (gateway endpoints, free) and SQS, ECR and Secrets
  Manager (interface endpoints), so that traffic stays off the NAT Gateway.
- Pods reach the internet (World Bank APIs, OpenRouter, Hugging Face) through the NAT Gateway.
- Security groups: ALB → nodes on 8000; nodes → Aurora on 5432; nodes → Neo4j on 7687.
- The web UI has **no login**. Before it is public, put it behind authentication: ALB with
  Amazon Cognito (`alb.ingress.kubernetes.io/auth-type: cognito`), or keep the ALB internal
  and reach it over a VPN. Starting runs and asking paid models should not be open to anyone.
- Add AWS WAF with a rate-limit rule on `/answer`: each answer costs money.

## Deploying a new version

A GitHub Actions job (next to `.github/workflows/ci.yml`) that, on a tag:

1. runs the tests, as CI does now;
2. builds the image and pushes it to ECR, tagged with the commit;
3. updates the image tag in the manifests (`kubectl set image`, or a commit to a GitOps repo
   watched by Argo CD).

Use GitHub's OIDC provider with an IAM role for the push, so no AWS keys are stored in GitHub.

**Changing the embedding model** is not a normal deploy: the index is bound to the
embedder (ADR 0003). Ingest into a new `table:` with the new model first, then switch the web
pods to that table.

## Cost, roughly

For a small, always-on setup (one region, on-demand prices, before free tiers; check the AWS
pricing pages for your region):

| Item | About, per month |
|---|---|
| EKS control plane | $73 |
| 2 × m6i.large nodes | $140 |
| ALB | $20 + traffic |
| NAT Gateway (one) | $35 + traffic |
| Aurora PostgreSQL, one db.t4g.medium | $60 + storage |
| DynamoDB on-demand, SQS, S3 | a few dollars at this size |
| GPU node (g5.xlarge), if always on | ~$730; scale it to 0, or use a hosted embedder |

For a learning project, phase 1 on a single small EC2 instance with `docker compose`, or
ECS Fargate with one task, costs a fraction of this. EKS earns its cost when there are several
services to scale apart.

## Tearing it down

```sh
kubectl delete ingress web          # removes the ALB first
eksctl delete cluster -f cluster.yaml
aws dynamodb delete-table --table-name libai-state
# and: the Aurora cluster, the ECR repository, the secrets, the S3 bucket
```
