<p align="center">
  <img src="images/simple_graph.svg" width="120" alt="Graphiti context graph">
</p>

<h1 align="center">Graphiti Bedrock MCP Server</h1>
<p align="center"><strong>Temporal knowledge-graph memory for AI agents — powered by AWS Bedrock</strong></p>

<div align="center">

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![AWS Bedrock](https://img.shields.io/badge/AWS-Bedrock-orange.svg)](https://aws.amazon.com/bedrock/)
[![Neo4j](https://img.shields.io/badge/Neo4j-5.26%2B-008CC1.svg)](https://neo4j.com/)
[![MCP](https://img.shields.io/badge/MCP-Compatible-purple.svg)](https://modelcontextprotocol.io/)
[![GitHub Stars](https://img.shields.io/github/stars/Cyb3rHash/graphiti-bedrock?style=social)](https://github.com/Cyb3rHash/graphiti-bedrock/stargazers)

</div>

> **Derivative work notice:** This repository is a **community-maintained derivative** of the [Graphiti](https://github.com/getzep/graphiti) project by [Zep](https://www.getzep.com). It adds first-class **AWS Bedrock** support to Graphiti's MCP server while preserving compatibility with the upstream architecture. It is **not** the official Graphiti project.

---

## Overview

### What is this?

**Graphiti Bedrock MCP Server** exposes [Graphiti](https://github.com/getzep/graphiti)'s temporally-aware knowledge graph through the [Model Context Protocol (MCP)](https://modelcontextprotocol.io/). AI assistants in **Cursor**, **Claude Desktop**, and other MCP clients can store, search, and reason over persistent graph memory — without sending data to OpenAI.

Graphiti organizes agent memory as:

| Component | Role |
|-----------|------|
| **Episodes** | Raw ingested content (conversations, documents, JSON) — the provenance layer |
| **Entities (nodes)** | People, preferences, procedures, organizations, and other extracted concepts |
| **Facts (edges)** | Relationships between entities, each with temporal validity windows |
| **Communities** | Higher-level summaries of related entity clusters |

Unlike static RAG pipelines, Graphiti **incrementally updates** the graph as new episodes arrive. When facts change, older facts are invalidated — not deleted — so agents can query what is true *now* or what was true *at a point in time*.

### Why AWS Bedrock?

Many teams already run AI workloads inside AWS and need:

- **Data residency** — keep LLM inference and embeddings inside your AWS account
- **Unified IAM** — authenticate with access keys, session tokens, or instance/task roles
- **Claude on Bedrock** — use Anthropic models through Bedrock's managed endpoints
- **Titan embeddings** — generate vectors with Amazon Titan without a separate embedding vendor

This fork wires Bedrock into Graphiti's factory layer so the MCP server can run entirely on AWS for both **LLM extraction** and **semantic search embeddings**.

### Why temporal memory?

Agents that only see the current chat window lose context across sessions. Graphiti gives them:

- **Persistent memory** partitioned by `group_id` (project, user, or domain)
- **Bi-temporal tracking** — when something was recorded vs. when it actually occurred (`reference_time`)
- **Hybrid retrieval** — semantic embeddings + keyword (BM25) + graph traversal
- **Structured extraction** — rich entity types (Preference, Procedure, Requirement, …) configured in YAML

### Benefits over OpenAI-only deployments

| OpenAI-only MCP setup | This project (Bedrock) |
|-----------------------|----------------------|
| Requires `OPENAI_API_KEY` for LLM + embeddings | Runs on Bedrock Claude + Titan |
| Data leaves AWS | Inference stays in your AWS region |
| Single vendor lock-in | Still supports OpenAI, Anthropic API, Gemini, Groq, Azure via config |
| — | Uses `AsyncAnthropicBedrock` for structured JSON extraction via Claude on Bedrock |

---

## Features

| Feature | Status | Notes |
|---------|--------|-------|
| AWS Bedrock LLM (Claude) | ✅ | Via `BedrockAnthropicClient` + `anthropic[bedrock]` |
| AWS Bedrock Embeddings (Titan) | ✅ | Via `BedrockEmbedderClient` + `InvokeModel` |
| Bedrock factory integration | ✅ | `LLMClientFactory` / `EmbedderFactory` `bedrock` provider |
| MCP protocol (HTTP + stdio) | ✅ | FastMCP; default HTTP at `/mcp/` |
| Cursor compatible | ✅ | Streamable HTTP transport |
| Claude Desktop compatible | ✅ | Via `mcp-remote` gateway |
| Neo4j backend | ✅ | Default in `config/config.yaml` |
| FalkorDB backend | ✅ | Docker combined container available |
| Hybrid search | ✅ | From `graphiti-core` |
| Temporal knowledge graph | ✅ | Bi-temporal facts, episode provenance |
| Graph memory tools | ✅ | `add_memory`, `search_nodes`, `search_memory_facts`, … |
| Rich entity types | ✅ | Preference, Procedure, Requirement, Person, … |
| Queue-based episode processing | ✅ | Async ingestion with `SEMAPHORE_LIMIT` |
| OpenAI / Anthropic / Gemini / Groq / Azure | ✅ | Switch providers in `config.yaml` |
| Docker deployment | ✅ | Neo4j and FalkorDB compose files |
| Cross-encoder reranking | ❌ | Uses `DummyCrossEncoder` (no reranking) |
| Bedrock in pre-built Docker image | ⚠️ | Default Docker configs still target OpenAI; use local `.env` + `config.yaml` for Bedrock |

---

## Architecture

```mermaid
flowchart TB
    User["User / Developer"]
    Cursor["Cursor IDE"]
    Claude["Claude Desktop\n(via mcp-remote)"]
    MCP["Graphiti MCP Server\n(FastMCP · port 8000)"]
    Graphiti["Graphiti Core\n(temporal graph engine)"]
    BedrockLLM["AWS Bedrock\nClaude (LLM)"]
    BedrockEmbed["AWS Bedrock\nTitan (Embeddings)"]
    Neo4j["Neo4j / FalkorDB\n(graph storage)"]

    User --> Cursor
    User --> Claude
    Cursor -->|"HTTP /mcp/"| MCP
    Claude -->|"stdio → mcp-remote → HTTP"| MCP
    MCP --> Graphiti
    Graphiti --> BedrockLLM
    Graphiti --> BedrockEmbed
    Graphiti --> Neo4j
```

**Request flow:**

1. An MCP client calls a tool such as `add_memory` or `search_nodes`.
2. The MCP server delegates to `graphiti-core`, which may call Bedrock for entity extraction or embedding generation.
3. Extracted entities and facts are written to Neo4j (or FalkorDB).
4. Search queries embed the query via Titan, then run hybrid retrieval over the graph.

---

## Project Structure

```
graphiti-bedrock/
├── mcp_server/                    # ← Primary focus of this fork
│   ├── main.py                    # Entry point (wraps graphiti_mcp_server)
│   ├── pyproject.toml             # MCP server deps (boto3, anthropic[bedrock])
│   ├── .env.example               # Bedrock + Neo4j environment template
│   ├── config/
│   │   ├── config.yaml            # Default Bedrock + Neo4j configuration
│   │   ├── config-docker-neo4j.yaml
│   │   ├── config-docker-falkordb.yaml
│   │   └── mcp_config_stdio_example.json
│   ├── src/
│   │   ├── graphiti_mcp_server.py # MCP tools, server lifecycle, health check
│   │   ├── config/schema.py       # Pydantic config + BedrockProviderConfig
│   │   ├── services/
│   │   │   ├── factories.py       # LLM / Embedder / DB factory (bedrock case)
│   │   │   ├── bedrock_anthropic_client.py  # Active Bedrock LLM client
│   │   │   ├── bedrock_embedder.py          # Titan embedding client
│   │   │   ├── bedrock_client.py            # Alternate Converse API client (unused by factory)
│   │   │   └── queue_service.py
│   │   ├── models/                # Entity/edge type definitions
│   │   └── utils/
│   ├── docker/                    # Dockerfiles + compose files
│   ├── docs/cursor_rules.md       # Recommended Cursor agent rules
│   └── tests/                     # MCP integration & factory tests
├── graphiti_core/                 # Upstream Graphiti library (vendored)
├── server/                        # Upstream FastAPI REST service (unchanged)
├── examples/                      # Upstream usage examples
├── tests/                         # Upstream core library tests
├── images/                        # Project assets
├── LICENSE                        # Apache 2.0
└── README.md                      # This file
```

---

## Requirements

| Requirement | Version / detail |
|-------------|------------------|
| Python | 3.10 or higher (`mcp_server/.python-version` pins 3.10) |
| Neo4j | 5.26+ (used in `docker/docker-compose-neo4j.yml`) |
| FalkorDB | 1.1.2+ (optional alternative backend) |
| AWS account | With Amazon Bedrock access enabled |
| Bedrock model access | Enable Claude and Titan models in the Bedrock console for your region |
| MCP client | Cursor, Claude Desktop, VS Code Copilot, or any MCP-compatible client |

### AWS authentication

The server uses **boto3** and **AsyncAnthropicBedrock**. Credentials are resolved in this order:

1. Explicit environment variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, optional `AWS_SESSION_TOKEN`)
2. Standard AWS credential chain (IAM instance/task role, `~/.aws/credentials`, SSO, etc.)

If access keys are omitted from `.env`, ensure the runtime environment has valid AWS credentials via IAM role or shared credentials file.

---

## Installation

All MCP server commands below assume you are in the `mcp_server/` directory.

### 1. Clone the repository

```bash
git clone https://github.com/Cyb3rHash/graphiti-bedrock.git
cd graphiti-bedrock/mcp_server
```

### 2. Install with uv (recommended)

```bash
# Install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create venv and install dependencies
uv sync

# Optional: additional LLM/embedder providers (Gemini, Groq, Voyage, …)
uv sync --extra providers
```

### 3. Install with pip

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

> The MCP server depends on `graphiti-core[falkordb]>=0.29.2`, `boto3>=1.34.0`, `anthropic[bedrock]>=0.107.1`, and `mcp>=1.27.2`.

### 4. Configure environment

```bash
cp .env.example .env
# Edit .env with your AWS and Neo4j credentials
```

### 5. Start Neo4j

**Option A — Docker Compose (recommended):**

```bash
docker compose -f docker/docker-compose-neo4j.yml up -d neo4j
```

**Option B — Neo4j Desktop:** Download from [neo4j.com/download](https://neo4j.com/download/) and create a local database.

**Option C — Standalone Docker:**

```bash
docker run -d \
  --name neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/your_password \
  neo4j:5.26.0
```

---

## Configuration

Configuration is loaded from **`config/config.yaml`**, overridden by **environment variables**, then **CLI flags**. Set `CONFIG_PATH` to use a different YAML file.

### Bedrock & AWS variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `AWS_REGION` | Yes | `us-east-1` in YAML | AWS region where Bedrock is enabled |
| `AWS_ACCESS_KEY_ID` | No* | — | IAM access key; omit when using instance/task role |
| `AWS_SECRET_ACCESS_KEY` | No* | — | IAM secret key |
| `AWS_SESSION_TOKEN` | No | — | Temporary session token (STS/SSO) |
| `LLM_PROVIDER` | No | `bedrock` | Active LLM provider (`bedrock`, `openai`, `anthropic`, …) |
| `EMBEDDER_PROVIDER` | No | `bedrock` | Active embedder provider |
| `BEDROCK_MODEL` | No | `anthropic.claude-haiku-4-5-20251001-v1:0` | Bedrock model ID for LLM calls |
| `BEDROCK_SMALL_MODEL` | No | Same as `BEDROCK_MODEL` | Smaller/fallback model for lightweight tasks |
| `BEDROCK_TEMPERATURE` | No | `0.1` | Generation temperature |
| `BEDROCK_MAX_TOKENS` | No | `4096` | Max output tokens per LLM call |
| `BEDROCK_EMBEDDING_MODEL` | No | `amazon.titan-embed-text-v2:0` | Titan embedding model ID |
| `BEDROCK_EMBEDDING_DIMENSIONS` | No | `1024` | Embedding vector dimensions |

\*Required unless the host provides credentials through the AWS default chain.

### Neo4j variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `NEO4J_URI` | Yes | `bolt://localhost:7687` | Bolt connection URI |
| `NEO4J_USER` | No | `neo4j` | Database username |
| `NEO4J_PASSWORD` | Yes | — | Database password |
| `NEO4J_DATABASE` | No | `neo4j` | Database name |
| `USE_PARALLEL_RUNTIME` | No | `false` | Neo4j parallel runtime (Enterprise) |

### Application variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GRAPHITI_GROUP_ID` | No | `main` | Namespace for graph data |
| `SEMAPHORE_LIMIT` | No | `10` | Max concurrent episode processing jobs |
| `CONFIG_PATH` | No | `config/config.yaml` | Path to YAML configuration |
| `GRAPHITI_TELEMETRY_ENABLED` | No | `true` | Set `false` to disable anonymous telemetry |

### FalkorDB variables (optional)

| Variable | Default | Description |
|----------|---------|-------------|
| `FALKORDB_URI` | `redis://localhost:6379` | Redis/FalkorDB URI |
| `FALKORDB_PASSWORD` | — | Password if required |
| `FALKORDB_DATABASE` | `default_db` | Graph database name |

### Example `.env` for Bedrock + Neo4j

```bash
# AWS Bedrock
AWS_REGION=us-east-2
AWS_ACCESS_KEY_ID=AKIA...
AWS_SECRET_ACCESS_KEY=...

LLM_PROVIDER=bedrock
EMBEDDER_PROVIDER=bedrock
BEDROCK_MODEL=us.anthropic.claude-haiku-4-5-20251003-v1:0
BEDROCK_SMALL_MODEL=us.anthropic.claude-haiku-4-5-20251003-v1:0
BEDROCK_TEMPERATURE=0.1
BEDROCK_MAX_TOKENS=4096
BEDROCK_EMBEDDING_MODEL=amazon.titan-embed-text-v2:0
BEDROCK_EMBEDDING_DIMENSIONS=1024

# Neo4j
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password

# Concurrency
SEMAPHORE_LIMIT=5
GRAPHITI_TELEMETRY_ENABLED=false
```

### YAML configuration

The shipped `config/config.yaml` sets Bedrock as the default LLM and embedder provider and Neo4j as the database:

```yaml
llm:
  provider: "bedrock"
  model: ${BEDROCK_MODEL:anthropic.claude-haiku-4-5-20251001-v1:0}

embedder:
  provider: "bedrock"
  model: ${BEDROCK_EMBEDDING_MODEL:amazon.titan-embed-text-v2:0}
  dimensions: ${BEDROCK_EMBEDDING_DIMENSIONS:1024}

database:
  provider: "neo4j"
```

Switch back to OpenAI at any time by changing `provider` values and supplying `OPENAI_API_KEY`.

---

## Running

### Start the MCP server

```bash
cd mcp_server
uv run main.py
```

Equivalent explicit forms:

```bash
uv run python main.py
uv run main.py --config config/config.yaml
uv run main.py --database-provider neo4j --transport http
```

### Startup behavior

On launch the server:

1. Loads configuration from YAML, `.env`, and CLI overrides
2. Creates Bedrock LLM (`BedrockAnthropicClient`) and embedder (`BedrockEmbedderClient`) via factories
3. Connects to Neo4j (or FalkorDB) and runs `build_indices_and_constraints()`
4. Clears stale embedding properties if using the Bedrock embedder (`repair_embeddings`)
5. Registers MCP tools and binds HTTP transport

Expected log output:

```
Running MCP server with streamable HTTP transport on 0.0.0.0:8000
MCP Endpoint: http://localhost:8000/mcp/
Using LLM provider: bedrock / anthropic.claude-haiku-4-5-20251001-v1:0
Using Embedder provider: bedrock
```

### Health check

```bash
curl http://localhost:8000/health
# {"status":"healthy","service":"graphiti-mcp"}
```

### Docker (Neo4j + MCP)

```bash
cd mcp_server
cp .env.example .env   # configure Bedrock credentials
docker compose -f docker/docker-compose-neo4j.yml up
```

> **Note:** The Docker Neo4j compose file mounts `config-docker-neo4j.yaml`, which defaults to OpenAI. For Bedrock in Docker, either mount `config/config.yaml` instead or add Bedrock environment variables and update the mounted config.

### stdio transport (Claude Desktop direct)

```bash
uv run main.py --transport stdio
```

---

## Cursor Setup

### 1. Start the server

```bash
cd mcp_server && uv run main.py --group-id my_project
```

### 2. Add MCP configuration

Create or edit `~/.cursor/mcp.json` (or your project's `.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "graphiti-bedrock": {
      "url": "http://localhost:8000/mcp/"
    }
  }
}
```

### 3. stdio alternative (no HTTP)

```json
{
  "mcpServers": {
    "graphiti-bedrock": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "/absolute/path/to/graphiti-bedrock/mcp_server",
        "main.py",
        "--transport",
        "stdio"
      ],
      "env": {
        "AWS_REGION": "us-east-2",
        "AWS_ACCESS_KEY_ID": "YOUR_KEY",
        "AWS_SECRET_ACCESS_KEY": "YOUR_SECRET",
        "LLM_PROVIDER": "bedrock",
        "EMBEDDER_PROVIDER": "bedrock",
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "your_password"
      }
    }
  }
}
```

### 4. Add agent rules

Copy guidance from [`mcp_server/docs/cursor_rules.md`](mcp_server/docs/cursor_rules.md) into Cursor **User Rules** so agents search memory before acting and persist preferences/procedures with `add_memory`.

---

## Claude Desktop Setup

Claude Desktop does not natively support HTTP MCP transport. Use the [`mcp-remote`](https://www.npmjs.com/package/mcp-remote) bridge.

### 1. Start the Graphiti MCP server

```bash
cd mcp_server && uv run main.py
```

### 2. Configure Claude Desktop

Edit `claude_desktop_config.json`:

- **macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows:** `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "graphiti-bedrock": {
      "command": "npx",
      "args": [
        "mcp-remote",
        "http://localhost:8000/mcp/"
      ]
    }
  }
}
```

### 3. Restart Claude Desktop

After restart, Graphiti tools (`add_memory`, `search_nodes`, …) appear in Claude's tool list.

---

## Supported Models

Models below appear in this repository's configuration and client code. **You must enable each model in the AWS Bedrock console** for your account and region before use.

### LLM — Anthropic Claude on Bedrock

| Model ID | Source | Role |
|----------|--------|------|
| `anthropic.claude-haiku-4-5-20251001-v1:0` | `config/config.yaml` default | Primary LLM |
| `us.anthropic.claude-haiku-4-5-20251003-v1:0` | `.env.example` | Cross-region inference profile example |

Any Claude model ID supported by `AsyncAnthropicBedrock` in your region can be set via `BEDROCK_MODEL`. The active client is `BedrockAnthropicClient`, which extends Graphiti's `AnthropicClient` for structured JSON extraction.

> **Implementation note:** `BedrockLLMClient` in `bedrock_client.py` provides an alternate Bedrock **Converse API** implementation but is **not** wired into `LLMClientFactory`. The factory uses `BedrockAnthropicClient`.

### Embeddings — Amazon Titan

| Model ID | Default | Dimensions |
|----------|---------|------------|
| `amazon.titan-embed-text-v2:0` | Yes | 1024 (configurable via `BEDROCK_EMBEDDING_DIMENSIONS`) |

The embedder calls `bedrock-runtime:InvokeModel` with `{"inputText": "..."}` and normalizes vectors to plain Python floats for Neo4j compatibility.

---

## AWS IAM Permissions

Minimum IAM policy for the credentials used by this server:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "BedrockInvoke",
      "Effect": "Allow",
      "Action": [
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream"
      ],
      "Resource": [
        "arn:aws:bedrock:*::foundation-model/anthropic.*",
        "arn:aws:bedrock:*::foundation-model/amazon.titan-embed-*"
      ]
    },
    {
      "Sid": "BedrockConverse",
      "Effect": "Allow",
      "Action": [
        "bedrock:Converse",
        "bedrock:ConverseStream"
      ],
      "Resource": [
        "arn:aws:bedrock:*::foundation-model/anthropic.*"
      ]
    }
  ]
}
```

Also ensure your account has **model access** enabled in **Amazon Bedrock → Model access** for the specific Claude and Titan models in your region.

For cross-region inference profiles (model IDs prefixed with `us.`, `eu.`, etc.), consult [AWS Bedrock inference profile documentation](https://docs.aws.amazon.com/bedrock/latest/userguide/cross-region-inference.html) and scope `Resource` ARNs accordingly.

---

## Neo4j Setup

**Docker (recommended):**

```bash
cd mcp_server && docker compose -f docker/docker-compose-neo4j.yml up -d neo4j
```

Default: `neo4j` / `demodemo`, Browser at [localhost:7474](http://localhost:7474), Bolt at `bolt://localhost:7687`.

Set `NEO4J_URI`, `NEO4J_USER`, and `NEO4J_PASSWORD` in `.env`. Graphiti creates indices automatically via `build_indices_and_constraints()` on startup — no manual Cypher required.

---

## Example Usage

```bash
# 1. Start Neo4j
cd mcp_server && docker compose -f docker/docker-compose-neo4j.yml up -d neo4j

# 2. Configure and run MCP server
cp .env.example .env && uv sync && uv run main.py

# 3. Verify, then connect Cursor (see Cursor Setup)
curl http://localhost:8000/health
```

Ask the agent to remember a preference — it calls `add_memory`, Graphiti extracts entities via Bedrock Claude, embeds with Titan, and writes to Neo4j. Search with `search_nodes` or `search_memory_facts`.

**Test scripts** (server must be running on port 8000):

```bash
uv run python test_full_integration.py   # full MCP tool workflow
uv run python test_embedder.py           # Titan embedding smoke test
```

---

## MCP Tools

| Tool | Description |
|------|-------------|
| `add_memory` | Ingest an episode (text, message, or JSON) into the graph |
| `add_triplet` | Add a single fact directly without LLM extraction |
| `search_nodes` | Hybrid search over entities; filter by `entity_types` |
| `search_memory_facts` | Search facts (edges); filter by date range |
| `summarize_saga` | Generate or refresh a saga summary |
| `build_communities` | Detect communities and produce summaries |
| `get_episode_entities` | Trace entities/facts created by episodes |
| `get_episodes` | Retrieve recent episodes for a group |
| `get_entity_edge` | Fetch a fact by UUID |
| `delete_episode` | Delete episode and cascade orphaned entities |
| `delete_entity_edge` | Delete a single fact |
| `clear_graph` | Clear all data for given group IDs |
| `get_status` | Server and database connection status |

---

## Bedrock Implementation Details

| Component | File | Role |
|-----------|------|------|
| `BedrockAnthropicClient` | `src/services/bedrock_anthropic_client.py` | LLM via `AsyncAnthropicBedrock`; structured JSON extraction |
| `BedrockEmbedderClient` | `src/services/bedrock_embedder.py` | Titan embeddings; `repair_embeddings` on startup |
| `BedrockLLMClient` | `src/services/bedrock_client.py` | Alternate Converse API client — **not used by factory** |
| `BedrockProviderConfig` | `src/config/schema.py` | Maps env vars to nested YAML config |
| Factories | `src/services/factories.py` | `case 'bedrock'` branches for LLM and embedder |

Set `llm.provider` / `embedder.provider` to `bedrock` in YAML or via `LLM_PROVIDER` / `EMBEDDER_PROVIDER` env vars. CLI `--llm-provider` does not yet list `bedrock` — use YAML/env.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Bedrock `AccessDeniedException` | Enable models in Bedrock console; verify IAM includes `InvokeModel` + `Converse` |
| Neo4j connection refused | Start Neo4j via compose; check `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` |
| `NoCredentialsError` | Set AWS keys in `.env` or attach an IAM role to the runtime |
| Bedrock throttling | Lower `SEMAPHORE_LIMIT` (try `3`) |
| Empty search after `add_memory` | Wait for async processing; check logs for JSON extraction errors |
| Neo4j vector type errors | Restart server — `repair_embeddings` clears stale embeddings on startup |
| Cursor won't connect | Verify `curl http://localhost:8000/health`; use exact URL `http://localhost:8000/mcp/` |
| Claude Desktop tools missing | Confirm `mcp-remote` reaches the server; restart Claude after config edits |
| LLM client fails at startup | Check `AWS_REGION` and model access; run `uv run python test_embedder.py` |

---

## FAQ

**Is this the official Graphiti project?** No — it is a community derivative at [Cyb3rHash/graphiti-bedrock](https://github.com/Cyb3rHash/graphiti-bedrock). Upstream: [getzep/graphiti](https://github.com/getzep/graphiti).

**Do I need OpenAI?** No, when both providers are set to `bedrock`.

**Which Bedrock LLM client runs?** `BedrockAnthropicClient` via the factory. `BedrockLLMClient` (Converse API) exists but is not wired in.

**FalkorDB instead of Neo4j?** Set `database.provider: falkordb` or `--database-provider falkordb`.

**Reranking?** Not with Bedrock defaults — `DummyCrossEncoder` is used.

**Namespace memory?** Set `GRAPHITI_GROUP_ID` or `--group-id`.

**Telemetry?** Anonymous stats from graphiti-core; disable with `GRAPHITI_TELEMETRY_ENABLED=false`.

---

## Roadmap

Community improvements under consideration:

- [ ] Bedrock-first Docker Compose config (mount `config.yaml` with Bedrock defaults)
- [ ] Add `bedrock` to CLI `--llm-provider` / `--embedder-provider` choices
- [ ] Bedrock cross-region inference profile documentation and CI smoke tests
- [ ] Optional Bedrock reranker integration (replace `DummyCrossEncoder`)
- [ ] Consolidate or remove unused `BedrockLLMClient` (Converse API path)
- [ ] Upstream contribution path for Bedrock support in official Graphiti MCP server

---

## Contributing

1. Fork [github.com/Cyb3rHash/graphiti-bedrock](https://github.com/Cyb3rHash/graphiti-bedrock)
2. Branch, implement (Bedrock code lives in `mcp_server/src/`), test:
   ```bash
   cd mcp_server && uv sync --group dev && uv run pytest tests/ -m "not integration"
   uv run ruff check src tests && uv run ruff format src tests
   ```
3. Open a PR with description and test plan

Style: Python 3.10+, 100-char lines, single quotes, Ruff + Pyright. Upstream core issues → [getzep/graphiti](https://github.com/getzep/graphiti/issues).

---

## Credits

This project builds on **[Graphiti](https://github.com/getzep/graphiti)** — an open-source temporal context graph engine developed by **[Zep](https://www.getzep.com)**.

| Resource | Link |
|----------|------|
| Original Graphiti repository | [github.com/getzep/graphiti](https://github.com/getzep/graphiti) |
| Graphiti documentation | [help.getzep.com/graphiti](https://help.getzep.com/graphiti/graphiti/overview) |
| Research paper | [Zep: A Temporal Knowledge Graph Architecture for Agent Memory (arXiv:2501.13956)](https://arxiv.org/abs/2501.13956) |
| Original MCP server | [mcp_server/README.md](mcp_server/README.md) |

**Graphiti Bedrock** is a derivative work that adds AWS Bedrock LLM and embedding support to the MCP server. All credit for the core graph engine, retrieval pipeline, and MCP tool design belongs to the Graphiti and Zep teams and contributors.

---

## License

This project is licensed under the **Apache License 2.0** — the same license as the upstream Graphiti project. See [LICENSE](LICENSE) for the full text.

```
Copyright 2024, Zep Software, Inc.  (upstream Graphiti components)
```

Derivative Bedrock integration code in this repository is contributed under the same Apache 2.0 license.
