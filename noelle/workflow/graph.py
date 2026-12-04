"""Workflow Graph data model and validation for the Noelle Hybrid Lab.

Supports sequential and branching pipelines, cycle detection, edge binding,
and YAML/JSON serialization.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from noelle.workflow.nodes import BaseNode, NODE_REGISTRY

YAML_SUFFIXES = (".yaml", ".yml")

# Readable id prefixes for new nodes; ``in_1`` matches the CLI's ``--input`` convention.
_ID_PREFIXES = {"input": "in"}


class EdgeError(ValueError):
    """An edge that would make the graph invalid. ``str(exc)`` is a user-facing reason."""


class ManifestError(ValueError):
    """A workflow manifest could not be read, parsed or written. ``str(exc)`` is user-facing."""


class PrivacyMode(str, Enum):
    LOCAL_ONLY = "local"
    HYBRID = "hybrid"
    CLOUD_ONLY = "cloud"


@dataclass
class Edge:
    """Directed connection between an output port and an input port."""
    from_node: str
    from_port: str
    to_node: str
    to_port: str

    def to_dict(self) -> dict[str, str]:
        return {
            "from_node": self.from_node,
            "from_port": self.from_port,
            "to_node": self.to_node,
            "to_port": self.to_port,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Edge:
        return cls(
            from_node=str(data["from_node"]),
            from_port=str(data["from_port"]),
            to_node=str(data["to_node"]),
            to_port=str(data["to_port"]),
        )


@dataclass
class WorkflowGraph:
    """Directed acyclic graph representation of an AI workflow."""
    id: str = "workflow-default"
    name: str = "Untitled Workflow"
    description: str = ""
    privacy_mode: PrivacyMode = PrivacyMode.HYBRID
    nodes: dict[str, BaseNode] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)

    def add_node(self, node: BaseNode) -> None:
        self.nodes[node.id] = node

    def remove_node(self, node_id: str) -> None:
        self.nodes.pop(node_id, None)
        self.edges = [e for e in self.edges if e.from_node != node_id and e.to_node != node_id]

    def connect(self, from_node: str, from_port: str, to_node: str, to_port: str) -> None:
        # Avoid duplicate edges
        for e in self.edges:
            if (e.from_node == from_node and e.from_port == from_port
                    and e.to_node == to_node and e.to_port == to_port):
                return
        self.edges.append(Edge(from_node, from_port, to_node, to_port))

    def disconnect(self, from_node: str, from_port: str, to_node: str, to_port: str) -> None:
        self.edges = [
            e for e in self.edges
            if not (e.from_node == from_node and e.from_port == from_port
                    and e.to_node == to_node and e.to_port == to_port)
        ]

    def check_edge(self, from_node: str, from_port: str, to_node: str, to_port: str) -> str | None:
        """Why ``from_node.from_port -> to_node.to_port`` cannot be added, or ``None`` if it can.

        Rejects unknown nodes/ports, self-loops, duplicate edges, a second edge into an
        already-connected input (the runner would silently keep only one) and cycles.
        """
        src = self.nodes.get(from_node)
        dst = self.nodes.get(to_node)
        if src is None:
            return f"Node '{from_node}' does not exist."
        if dst is None:
            return f"Node '{to_node}' does not exist."
        if from_node == to_node:
            return f"'{src.title}' cannot connect to itself (self-loop)."
        if from_port not in src.output_ports():
            return f"'{src.title}' has no output port '{from_port}'."
        if to_port not in dst.input_ports():
            return f"'{dst.title}' has no input port '{to_port}'."
        for e in self.edges:
            if (e.from_node, e.from_port, e.to_node, e.to_port) == (from_node, from_port, to_node, to_port):
                return f"'{src.title}.{from_port}' is already connected to '{dst.title}.{to_port}'."
        for e in self.edges:
            if e.to_node == to_node and e.to_port == to_port:
                return f"Input '{to_port}' of '{dst.title}' is already connected. Remove that connection first."
        try:
            self.topological_sort()
        except ValueError:
            return "The workflow already contains a cycle. Remove it before adding connections."
        self.edges.append(Edge(from_node, from_port, to_node, to_port))
        try:
            self.topological_sort()
        except ValueError:
            return f"Connecting '{src.title}' to '{dst.title}' would create a cycle."
        finally:
            self.edges.pop()
        return None

    def connect_checked(self, from_node: str, from_port: str, to_node: str, to_port: str) -> Edge:
        """Add a validated edge (see :meth:`check_edge`); raises :class:`EdgeError` with the reason."""
        reason = self.check_edge(from_node, from_port, to_node, to_port)
        if reason:
            raise EdgeError(reason)
        edge = Edge(from_node, from_port, to_node, to_port)
        self.edges.append(edge)
        return edge

    def next_node_id(self, node_type: str) -> str:
        """The first free id of the form ``<prefix>_<n>`` for a new node of ``node_type``."""
        prefix = _ID_PREFIXES.get(node_type, node_type or "node")
        index = 1
        while f"{prefix}_{index}" in self.nodes:
            index += 1
        return f"{prefix}_{index}"

    def has_cloud_nodes(self) -> bool:
        return any(n.is_cloud for n in self.nodes.values())

    def get_cloud_nodes(self) -> list[BaseNode]:
        return [n for n in self.nodes.values() if n.is_cloud]

    def topological_sort(self) -> list[str]:
        """Return node IDs in topologically sorted execution order.

        Raises:
            ValueError: If a directed cycle is detected.
        """
        in_degree: dict[str, int] = {nid: 0 for nid in self.nodes}
        adj: dict[str, list[str]] = {nid: [] for nid in self.nodes}

        for edge in self.edges:
            if edge.from_node in self.nodes and edge.to_node in self.nodes:
                adj[edge.from_node].append(edge.to_node)
                in_degree[edge.to_node] += 1

        queue = [nid for nid, deg in in_degree.items() if deg == 0]
        order: list[str] = []

        while queue:
            curr = queue.pop(0)
            order.append(curr)
            for neighbor in adj[curr]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(order) != len(self.nodes):
            raise ValueError("Directed cycle detected in workflow graph")

        return order

    def connection_issues(self) -> list[str]:
        """Structural problems that make a graph unexecutable: endpoints, ports, duplicate inputs, cycles.

        This is what the runner needs: :meth:`validate` adds the privacy/provider rules on top.
        """
        issues: list[str] = []
        for edge in self.edges:
            if edge.from_node not in self.nodes:
                issues.append(f"Edge references nonexistent source node '{edge.from_node}'")
                continue
            if edge.to_node not in self.nodes:
                issues.append(f"Edge references nonexistent destination node '{edge.to_node}'")
                continue
            src, dst = self.nodes[edge.from_node], self.nodes[edge.to_node]
            if edge.from_port not in src.output_ports():
                issues.append(f"Edge from '{edge.from_node}' uses unknown output port '{edge.from_port}'")
            if edge.to_port not in dst.input_ports():
                issues.append(f"Edge into '{edge.to_node}' uses unknown input port '{edge.to_port}'")
        seen_edges: set[tuple[str, str, str, str]] = set()
        seen_inputs: set[tuple[str, str]] = set()
        for edge in self.edges:
            key = (edge.from_node, edge.from_port, edge.to_node, edge.to_port)
            if key in seen_edges:
                issues.append(f"Duplicate edge '{edge.from_node}.{edge.from_port}' -> "
                              f"'{edge.to_node}.{edge.to_port}'")
            seen_edges.add(key)
            input_key = (edge.to_node, edge.to_port)
            if input_key in seen_inputs:
                issues.append(f"Input '{edge.to_port}' of '{edge.to_node}' has more than one incoming edge")
            seen_inputs.add(input_key)
        try:
            self.topological_sort()
        except ValueError as exc:
            issues.append(str(exc))
        return issues

    def validate(self) -> list[str]:
        """Validate integrity of node connections and provider configurations."""
        issues = self.connection_issues()

        if self.privacy_mode == PrivacyMode.LOCAL_ONLY and self.has_cloud_nodes():
            cloud_names = [f"'{n.id}' ({n.provider_id})" for n in self.get_cloud_nodes()]
            issues.append(f"Privacy Mode is Local-Only, but cloud nodes exist: {', '.join(cloud_names)}")

        blocked = self.local_only_violations()
        if blocked:
            names = [f"'{n.id}' ({n.provider_id})" for n in blocked]
            issues.append(f"Nodes marked Local only target a cloud provider: {', '.join(names)}")

        for node, result in self.compatibility_issues():
            issues.append(f"'{node.title}' ({node.id}): {result.reason}")

        return issues

    def compatibility_issues(self, matrix: Any = None, *, include_warnings: bool = False) -> list[tuple[BaseNode, Any]]:
        """Nodes whose provider/model cannot serve the node's modality (PRD §3).

        Uses ``matrix`` (a :class:`~noelle.providers.discovery.CapabilityMatrix`) or the current
        cached/static matrix -- never the network. Returns ``(node, Compatibility)`` pairs; only
        blocking results unless ``include_warnings``.
        """
        if matrix is None:
            from noelle.providers.discovery import current_matrix

            matrix = current_matrix()
        found: list[tuple[BaseNode, Any]] = []
        for node in self.nodes.values():
            modality = getattr(node, "modality", None)
            if not modality:
                continue
            result = matrix.check(node.provider_id, modality, node.model_id)
            if result.blocking or (include_warnings and result.severity == "warning"):
                found.append((node, result))
        return found

    def local_only_violations(self) -> list[BaseNode]:
        """Nodes marked Local only (sensitive) that are configured for a cloud provider."""
        return [n for n in self.nodes.values() if n.local_only and n.is_cloud]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "privacy_mode": PrivacyMode(self.privacy_mode).value,
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkflowGraph:
        graph = cls(
            id=data.get("id", "workflow-default"),
            name=data.get("name", "Untitled Workflow"),
            description=data.get("description", ""),
            privacy_mode=PrivacyMode(data.get("privacy_mode", "hybrid")),
        )
        for nd in data.get("nodes", []):
            if not isinstance(nd, dict):
                raise ValueError("every node must be an object")
            if "id" not in nd:
                raise KeyError("'id'")
            if nd.get("id") in (None, ""):
                raise ValueError("every node needs a non-empty 'id'")
            node_id = str(nd["id"])
            if node_id in graph.nodes:
                raise ValueError(f"duplicate node id '{node_id}'")
            ntype = str(nd.get("node_type", "base"))
            node_cls = NODE_REGISTRY.get(ntype)
            if node_cls is None:
                raise ValueError(f"unknown node type '{ntype}' for node '{node_id}'")
            node = node_cls.from_dict({**nd, "id": node_id})
            graph.add_node(node)
        for ed in data.get("edges", []):
            if not isinstance(ed, dict):
                raise ValueError("every edge must be an object")
            graph.edges.append(Edge.from_dict(ed))
        return graph

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> WorkflowGraph:
        return cls.from_dict(json.loads(json_str))

    def to_yaml(self) -> str:
        return _yaml_module().safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    @classmethod
    def from_yaml(cls, yaml_str: str) -> WorkflowGraph:
        return cls.from_dict(_yaml_module().safe_load(yaml_str))

    # ------------------------------------------------------------ manifests
    def dumps(self, fmt: str = "json") -> str:
        """Serialize as a manifest: ``fmt`` is ``"json"`` or ``"yaml"``."""
        return self.to_yaml() if fmt == "yaml" else self.to_json()

    @classmethod
    def loads(cls, text: str, fmt: str | None = None) -> WorkflowGraph:
        """Parse a JSON or YAML manifest (``fmt=None`` tries JSON, then YAML).

        Raises :class:`ManifestError` with a user-facing message for any malformed content.
        """
        data: Any = None
        try:
            if fmt == "yaml":
                data = _yaml_module().safe_load(text)
            elif fmt == "json":
                data = json.loads(text)
            else:
                try:
                    data = json.loads(text)
                except ValueError:
                    data = _yaml_module().safe_load(text)
        except ManifestError:
            raise
        except Exception as exc:  # noqa: BLE001 - JSON and YAML parser errors share no base class
            kind = fmt.upper() if fmt else "JSON or YAML"
            raise ManifestError(f"The workflow file is not valid {kind}: {exc}") from exc
        if not isinstance(data, dict):
            raise ManifestError("The workflow file does not contain a workflow definition.")
        try:
            # Accept the documented PRD shape (type/provider/model, nodes chained in order)
            # in every loader, so the GUI and the headless CLI read the same manifests.
            from noelle.workflow.batch import normalize_manifest

            data, _extras = normalize_manifest(data)
            return cls.from_dict(data)
        except KeyError as exc:
            raise ManifestError(f"The workflow file is missing a required field: {exc}") from exc
        except (TypeError, ValueError, AttributeError) as exc:
            raise ManifestError(f"The workflow file is invalid: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - batch.ManifestError is an independent error class
            raise ManifestError(f"The workflow file is invalid: {exc}") from exc

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write a manifest; ``.yaml``/``.yml`` paths are written as YAML, anything else as JSON."""
        target = Path(path)
        text = self.dumps("yaml" if target.suffix.lower() in YAML_SUFFIXES else "json")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write(text)
                os.replace(tmp_name, target)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        except OSError as exc:
            raise ManifestError(f"Could not save the workflow to {target}: {exc.strerror or exc}") from exc
        return target

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> WorkflowGraph:
        """Read a JSON or YAML manifest written by :meth:`save` (or by hand)."""
        source = Path(path)
        try:
            text = source.read_text(encoding="utf-8")
        except OSError as exc:
            raise ManifestError(f"Could not open {source}: {exc.strerror or exc}") from exc
        except UnicodeDecodeError as exc:
            raise ManifestError(f"{source} is not a text workflow file.") from exc
        suffix = source.suffix.lower()
        fmt = "yaml" if suffix in YAML_SUFFIXES else ("json" if suffix == ".json" else None)
        return cls.loads(text, fmt)


def _yaml_module() -> Any:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - PyYAML is a core dependency
        raise ManifestError("YAML workflow files need PyYAML, which is not installed.") from exc
    return yaml
