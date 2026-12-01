from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml


@dataclass(frozen=True)
class AgentPack:
    agent_id: str
    directory: Path
    config: dict[str, Any]
    build_graph: Callable[[], Any]

    def public_metadata(self) -> dict[str, Any]:
        return {
            "id": self.agent_id,
            "name": self.config.get("name", self.agent_id),
            "description": self.config.get("description", ""),
            "roles": self.config.get("roles", []),
            "sample_prompts": self.config.get("sample_prompts", []),
            "rbac": self.config.get("rbac", {}),
            "steps": self.config.get("steps", []),
            "circuit_breaker": self.config.get("circuit_breaker", {}),
        }


def discover_agents(agents_dir: Path | str) -> dict[str, AgentPack]:
    """Load every agent pack containing an agent.yaml below ``agents_dir``."""
    root = Path(agents_dir).resolve()
    discovered: dict[str, AgentPack] = {}
    if not root.is_dir():
        return discovered

    for config_path in sorted(root.rglob("agent.yaml")):
        pack_dir = config_path.parent.resolve()
        try:
            pack_dir.relative_to(root)
        except ValueError:
            continue

        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError(f"{config_path} must contain a YAML mapping")

        agent_id = str(config.get("id") or pack_dir.name)
        graph_file = pack_dir / str(config.get("graph", "graph.py"))
        if not graph_file.is_file():
            raise FileNotFoundError(f"Agent '{agent_id}' is missing {graph_file}")

        module_name = f"_agent_pack_{agent_id.replace('-', '_')}_{abs(hash(pack_dir))}"
        spec = importlib.util.spec_from_file_location(module_name, graph_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load graph builder from {graph_file}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise

        build_graph = getattr(module, str(config.get("graph_builder", "build_graph")), None)
        if not callable(build_graph):
            raise TypeError(
                f"Agent '{agent_id}' must export callable "
                f"{config.get('graph_builder', 'build_graph')}()"
            )
        if agent_id in discovered:
            raise ValueError(f"Duplicate agent id '{agent_id}'")
        discovered[agent_id] = AgentPack(agent_id, pack_dir, config, build_graph)
    return discovered
