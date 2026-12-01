# Plug-and-Play Agent Control Plane

A zero-Docker, local-first control plane for discovering and running Python
LangGraph agent packs. Agent packs live under `agents/`; each contains an
`agent.yaml` manifest and a `graph.py` module exporting `build_graph()`.

## Run locally

```powershell
.\.venv\Scripts\python.exe -m uvicorn core.web:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000). Runs are checkpointed in
`data/checkpoints.db` and use async SQLite; no external model or Docker runtime
is needed for the demo pack.

Run the offline checkpoint tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest
```