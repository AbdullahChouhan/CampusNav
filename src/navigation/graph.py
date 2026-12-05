"""Topological navigation graph and Dijkstra shortest-path router for F-Block."""

from __future__ import annotations

import heapq
from pathlib import Path
from typing import Any
import yaml


FLOOR_ORDER = {"G": 0, "F1": 1, "F2": 2, "F3": 3}


class CampusNavigator:
    """Loads F-Block multi-floor topology and computes shortest paths via Dijkstra's algorithm."""

    def __init__(self, config_path: str | Path = "configs/navigation_graph.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.floors: dict[str, dict[str, Any]] = self.cfg["floors"]
        self.rooms_by_floor: dict[str, list[dict[str, str]]] = self.cfg["rooms"]

        self.node_info: dict[str, dict[str, Any]] = {}
        self.adj: dict[str, list[tuple[str, float, str | None]]] = {}
        self.class_to_nodes: dict[str, list[str]] = {}

        for floor_code, fdata in self.floors.items():
            for node_id, meta in fdata["nodes"].items():
                info = dict(meta)
                info["id"] = node_id
                info["floor"] = floor_code
                info["floor_name"] = fdata["name"]
                self.node_info[node_id] = info
                self.adj.setdefault(node_id, [])
                mc = meta.get("model_class")
                if mc:
                    self.class_to_nodes.setdefault(mc, []).append(node_id)

            for u, v, w in fdata["edges"]:
                self.adj[u].append((v, float(w), None))
                self.adj[v].append((u, float(w), None))

        for u, v, w, via in self.cfg.get("vertical_edges", []):
            self.adj[u].append((v, float(w), via))
            self.adj[v].append((u, float(w), via))

        # Room lookup maps: (floor, room_name) -> node_id
        self.room_lookup: dict[tuple[str, str], str] = {}
        for floor_code, entries in self.rooms_by_floor.items():
            for entry in entries:
                self.room_lookup[(floor_code, entry["name"])] = entry["node"]

    def get_directory(self) -> dict[str, Any]:
        """Return floor metadata and selectable rooms for UI cascading dropdowns."""
        return {
            "floors": [
                {"code": code, "name": fdata["name"]}
                for code, fdata in self.floors.items()
            ],
            "rooms": {
                code: [entry["name"] for entry in entries]
                for code, entries in self.rooms_by_floor.items()
            },
        }

    def resolve_room(self, floor: str, room_name: str) -> str:
        """Resolve a (floor, room_name) selection into its graph node ID."""
        key = (floor, room_name)
        if key in self.room_lookup:
            return self.room_lookup[key]
        if room_name in self.node_info:
            return room_name
        raise ValueError(f"Unknown room '{room_name}' on floor '{floor}'.")

    def resolve_prediction_to_node(
        self,
        predicted_class: str,
        floor_hint: str | None = None,
    ) -> tuple[str, list[str]]:
        """Map a ResNet-18 model class to a concrete graph node using an optional floor hint.

        Returns (resolved_node_id, candidate_floors).
        """
        candidates = self.class_to_nodes.get(predicted_class, [])
        if not candidates:
            raise ValueError(f"Predicted class '{predicted_class}' is not mapped in navigation graph.")

        candidate_floors = sorted(
            {self.node_info[n]["floor"] for n in candidates},
            key=lambda fl: FLOOR_ORDER.get(fl, 99),
        )

        if floor_hint:
            matching = [n for n in candidates if self.node_info[n]["floor"] == floor_hint]
            if matching:
                return matching[0], candidate_floors

        return candidates[0], candidate_floors

    def shortest_path(self, start_node: str, end_node: str) -> dict[str, Any]:
        """Compute the shortest weighted path between start_node and end_node using Dijkstra."""
        if start_node not in self.node_info:
            raise ValueError(f"Unknown start node: {start_node}")
        if end_node not in self.node_info:
            raise ValueError(f"Unknown end node: {end_node}")

        dist: dict[str, float] = {start_node: 0.0}
        prev: dict[str, tuple[str, str | None]] = {}
        pq: list[tuple[float, str]] = [(0.0, start_node)]

        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, float("inf")):
                continue
            if u == end_node:
                break
            for v, w, via in self.adj[u]:
                nd = d + w
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    prev[v] = (u, via)
                    heapq.heappush(pq, (nd, v))

        if end_node not in dist:
            raise RuntimeError(f"No path found between {start_node} and {end_node}.")

        path: list[str] = []
        vias: list[str | None] = []
        cur = end_node
        while cur != start_node:
            path.append(cur)
            p, via = prev[cur]
            vias.append(via)
            cur = p
        path.append(start_node)
        path.reverse()
        vias.reverse()

        instructions = self._build_instructions(path, vias)
        floors_visited: list[str] = []
        for nid in path:
            fl = self.node_info[nid]["floor"]
            if not floors_visited or floors_visited[-1] != fl:
                floors_visited.append(fl)

        return {
            "start_node": start_node,
            "end_node": end_node,
            "path": path,
            "total_cost": dist[end_node],
            "floors_visited": floors_visited,
            "instructions": instructions,
        }

    def _build_instructions(self, path: list[str], vias: list[str | None]) -> list[str]:
        if len(path) == 1:
            info = self.node_info[path[0]]
            return [f"You are already at {info['label']} ({info['floor_name']})."]

        steps: list[str] = []
        start_info = self.node_info[path[0]]
        steps.append(f"Start at {start_info['label']} ({start_info['floor_name']}).")

        i = 0
        while i < len(path) - 1:
            u = path[i]
            v = path[i + 1]
            u_info = self.node_info[u]
            v_info = self.node_info[v]

            if u_info["floor"] != v_info["floor"]:
                # Coalesce multi-floor climbs in the same stairwell into one instruction
                shaft_name = vias[i] or "Stairs"
                j = i + 1
                while j < len(path) - 1 and self.node_info[path[j]]["floor"] != self.node_info[path[j + 1]]["floor"] and vias[j] == vias[i]:
                    j += 1
                dest_info = self.node_info[path[j]]
                delta = FLOOR_ORDER[dest_info["floor"]] - FLOOR_ORDER[u_info["floor"]]
                direction = "UP" if delta > 0 else "DOWN"
                n_floors = abs(delta)
                unit = "floor" if n_floors == 1 else "floors"
                steps.append(
                    f"Take {shaft_name} {direction} {n_floors} {unit} to {dest_info['floor_name']} ({dest_info['label']})."
                )
                i = j
            else:
                steps.append(f"Walk to {v_info['label']} ({v_info['floor_name']}).")
                i += 1

        end_info = self.node_info[path[-1]]
        steps.append(f"Arrive at {end_info['label']} ({end_info['floor_name']}).")
        return steps
