# Plug-and-Play AI Agent Control Plane

## 1. Project Overview & Live Links

This is a governed, zero-Docker Python control plane for building and running
AI agents. It uses LangGraph for workflows, FastAPI for the local web API,
SQLite for run checkpoints and local demo data, and LanceDB as vectorDB for policy search
and approved lessons.

- Live UI: [https://bprafull.github.io/plug-and-play-ai-agents/](https://bprafull.github.io/plug-and-play-ai-agents/)
- API service: [https://plug-and-play-ai-agents.onrender.com](https://plug-and-play-ai-agents.onrender.com)

The code is split into two parts:

- `core/` is the trusted runtime. It discovers packs, checks permissions,
  runs and checkpoints graphs, streams events, and provides shared tools.
- `agents/` contains swappable packs. Each pack owns its manifest, prompts,
  tools, graph, knowledge documents, and evaluation cases.

The runtime does not need Docker. The `demo_sandbox` pack runs without model
API calls. Other packs can use configured model providers or their own offline
fallbacks.

## 2. Quick Start (Run Locally in 60 Seconds)

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Bprafull/plug-and-play-ai-agents.git
cd plug-and-play-ai-agents
uv sync --dev
```

Create a `.env` file in the repository root. Blank values keep the local demo
and test suite offline:

```dotenv
PRIMARY_MODEL=
BACKUP_MODEL=
GEMINI_API_KEY=
OPENROUTER_API_KEY=
```

To enable model calls, set the model names and keys you use. Do not commit
`.env` or paste real keys into source files.

Run the test suite and the AP Invoice evaluation:

```bash
uv run pytest
uv run python -m core.eval_runner --agent ap_invoice
```

Start the web app:

```bash
uv run python -m uvicorn core.web:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000). Runs use
`data/checkpoints.db`; the AP Invoice demo seeds its local ERP data in
`data/ap_erp.db`.

## 3. How to Create and Plug In Your Own Agent (Step-by-Step)

### Step 1: Copy the starter pack

Use either PowerShell or a Unix-like shell:

```powershell
Copy-Item -Recurse agents/_template agents/my_agent
```

```bash
cp -r agents/_template agents/my_agent
```

The template graph and tool are placeholders. Replace them before running the
new pack.

### Step 2: Configure `agent.yaml`

The registry uses `id` as the pack ID when present. Otherwise, it uses the
folder name. A minimal manifest looks like this:

```yaml
id: my_agent
name: My Agent
description: Reviews a request and checks it against team policy.
graph: graph.py
graph_builder: build_graph
roles:
  - analyst
allowed_knowledge_visibilities:
  analyst:
    - public
tool_allowlist:
  analyst:
    - search_knowledge
    - lookup_record
hitl_threshold: 10000
circuit_breaker:
  max_steps: 8
  max_retries: 2
  node_timeout_s: 20
sample_prompts:
  - Check record A-123 against the current policy.
steps:
  - intake_node
  - policy_node
  - review_node
```

Set these fields for the pack:

| Field | What it controls |
|---|---|
| `name` | Name shown in the web interface. |
| `description` | Short explanation shown to people choosing a pack. |
| `roles` | Roles allowed to start runs for this pack. |
| `allowed_knowledge_visibilities` | Map each role to the visibility labels it may retrieve, such as `public` or `clerk`. This is the manifest key for allowed visibilities. |
| `tool_allowlist` | Map each role to its permitted tool names. This is the manifest key for allowed tools. |
| `hitl_threshold` | Amount above which your graph should request human approval. The graph must route to `interrupt()` when the threshold or a tool rule requires approval. |
| `circuit_breaker.max_steps` | Maximum graph node calls for one run. |
| `circuit_breaker.max_retries` | Retry limit your graph should use for recoverable checks. |
| `circuit_breaker.node_timeout_s` | Maximum time allowed for one graph node. |
| `sample_prompts` | Example prompts shown as one-click choices in the UI. |

`graph` names the Python graph file, and `graph_builder` names its builder
function. `steps` names the nodes shown in the UI timeline. If the role needs
to stop or approve runs, add the matching permissions under `rbac`, for
example `stop`, `approve`, and `reject`.

### Step 3: Define prompts and strict output schemas

In `prompts.py`, keep a version string and use Pydantic v2 models to describe
the exact fields your agent may return. Optional values default to `None`, so
missing information stays unknown instead of being guessed.

```python
from typing import Optional

from pydantic import BaseModel, ConfigDict, StrictFloat, StrictStr

PROMPT_VERSION = "my_agent_v1.0"


class IntakeOutput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    record_id: Optional[StrictStr] = None
    vendor_name: Optional[StrictStr] = None
    amount: Optional[StrictFloat] = None
```

Use a separate output model for each stage when the stages need different
fields. Include a clear system prompt that says when to return `null` and
requires citations to use only retrieved document IDs.

### Step 4: Add domain tools in `tools.py`

Keep database access and domain actions in this file. Validate arguments and
return a structured result. For writes, require a stable `idempotency_key`
and put a unique constraint on it in SQLite. A retry with the same key should
return the existing result rather than insert another row.

```sql
CREATE TABLE payouts (
    payout_id INTEGER PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL
);
```

Declare tools and their approval rule in `agent.yaml` when they should also
be available over MCP:

```yaml
tools:
  stage_payout:
    handler: erp_tools.stage_payout
    description: Create a payout request.
    requires_approval: true
```

Make sure the active role also has `stage_payout` in `tool_allowlist`, and
that `graph.py` exposes the declared handler reference. In the graph, call
`check_tool_call` before the tool. If it reports `requires_approval`, pause
with `interrupt()` and do not call the write tool until approval is received.
Also pass the run's stable idempotency key to the tool.

### Step 5: Wire a LangGraph workflow in `graph.py`

Export an uncompiled `StateGraph` from the configured `build_graph()` function.
Use the shared components at the boundaries of your workflow:

- `core.guardrails.check_input` checks the prompt and redacts common PII before
  it reaches a model or log.
- `core.llm_router.LLMRouter.generate` sends structured requests to the
  configured primary and backup providers.
- `core.rag.search_knowledge` retrieves only the visibility labels allowed
  for the active role. `LanceDBMemoryStore` can hold approved lessons.
- `check_tool_call` checks role access, duplicate keys, and approval rules
  before a tool runs.
- `core.guardrails.check_output` checks citations and output content before
  returning it.
- LangGraph `interrupt()` pauses a run that needs a person. The runtime
  checkpoints the graph and resumes it with a `Command`.

For example, choose the RAG visibility list from the role in the state:

```python
role = state["role"]
allowed = AGENT_CONFIG["allowed_knowledge_visibilities"][role]
documents = search_knowledge(
    "my_agent",
    query=state["prompt"],
    role=role,
    allowed_visibilities=allowed,
    top_k=3,
)
```

Compile the graph in the control plane, not in `build_graph()`. That lets the
runtime attach its SQLite checkpointer and enforce the node limits.

### Step 6: Add policy documents and evaluation cases

Put Markdown files under `agents/my_agent/knowledge/`. Add YAML frontmatter
with a stable `doc_id`, a `role_visibility`, and an `effective_date`:

```markdown
---
doc_id: travel-policy
role_visibility: public
effective_date: "2026-01-15"
---

# Travel policy

Add the policy text here.
```

Put one JSON object per line in `agents/my_agent/evals.jsonl`. For example:

```json
{"case_id":"travel-policy-recall","type":"rag","expected_doc_id":"travel-policy","retrieved_doc_ids":["travel-policy"],"cited_doc_ids":["travel-policy"]}
```

Use cases to cover expected document retrieval, restricted documents,
abstention when evidence is missing, citations, and expected node or tool
sequences.

### Step 7: Restart and test the pack

The registry scans `agents/` for `agent.yaml` and imports each pack's graph.
Restart Uvicorn after adding or changing a pack. No changes to `core/` are
needed.

```bash
uv run python -m core.eval_runner --agent my_agent
```

The evaluator writes `reports/latest_eval.json` and
`reports/monitoring_report.md`.

## 4. Running via FastMCP (Claude Code / VS Code MCP)

Start the AP Invoice pack over local stdio:

```bash
uv run python -m core.mcp_server --agent ap_invoice --role ap_clerk
```

Configure Claude Code or VS Code to start that command as an MCP server. The
server registers tools declared by the selected pack. Before each call,
Layer 2 checks the role's `tool_allowlist`, arguments, idempotency key, and
approval rule. A tool not allowed for the selected role is rejected. A tool
that requires human approval is also rejected over MCP instead of bypassing
the graph's approval step.

The AP Invoice manifest currently defines role allow-lists but no `tools:`
handler declarations. The command starts the server, but it will expose no AP
tools until those declarations are added. An allow-list controls permission;
it does not register a tool by itself.

## 5. Architecture & Security Design Decisions

| Decision | How it works | Why it matters |
|---|---|---|
| Role-filtered LanceDB search | Search applies SQL `WHERE role_visibility IN (...)` as a pre-filter before vector or keyword ranking. | Chunks outside the active role's allowed visibility do not enter its search results. |
| Three guardrail layers | Input checks block known prompt injection and redact PII. Tool checks enforce role access, idempotency, and approval rules. Output checks reject fabricated citations, restricted terms, and unmasked PII. | Each boundary is checked before data is used, a tool is run, or an answer is returned. |
| SQLite checkpoints and human review | `AsyncSqliteSaver` stores graph state. LangGraph `interrupt()` pauses for a decision, then resumes from the checkpoint with a `Command`. | A paused run can continue without repeating completed steps. |
| Mid-run Stop Switch | The runtime keeps a stop flag and active task for each thread. It checks the flag before each node and cancels the active task when asked to stop. | A user can halt a running graph instead of waiting for it to finish. |
| Deterministic evaluations | The evaluator reports Recall@3, RBAC leak rate, citation grounding, and trajectory and cost. The last dimension includes node or tool sequence accuracy, p50 and p95 latency, and average cost. | The same JSONL cases produce comparable results without requiring model calls. |
