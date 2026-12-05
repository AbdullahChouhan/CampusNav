"""Programmatic F-Block floor plan renderer with start/end highlights and directional route arrows.

Supports optional custom background floor plan PNGs placed in `assets/floorplans/floor_<code_lower>.png`
(e.g., `floor_g.png`, `floor_f1.png`, `floor_f2.png`, `floor_f3.png`). When not present, crisp
architectural schematics are rendered automatically.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image

from src.navigation.graph import CampusNavigator


FLOOR_CALLOUTS: dict[str, list[tuple[float, float, str]]] = {
    "G": [
        (50, 95, "North Exit  |  Female WC"),
        (50, 5, "South Exit  |  Male WC"),
        (22, 20, "Teacher's Cafe\n(attached)"),
        (50, 61, "Main Exit &\nStairs -> F1 South Jct"),
    ],
    "F1": [
        (50, 96, "Tea Room  |  Female WC (Staff)"),
        (50, 4, "Male WC (Staff)"),
        (50, 27, "HOD & CS Office\n(Stairs <-> Lobby)"),
        (50, 72, "Prof. Offices"),
        (18, 22, "Prof.\nOffices"),
        (82, 22, "Prof.\nOffices"),
    ],
    "F2": [
        (50, 96, "Lab 12  |  Assistant's Office  |  Female WC"),
        (50, 4, "Male WC"),
        (18, 20, "F201 - F209"),
        (82, 20, "F210-F211\nFYP Lab, Security\nIncubation, Prayer"),
    ],
    "F3": [
        (50, 96, "Lab 18  |  Female WC"),
        (50, 4, "Male WC"),
        (18, 20, "F301 - F309"),
        (82, 20, "F310-F311\nLabs 13 - 17"),
    ],
}


def _draw_architectural_base(ax: plt.Axes, floor_code: str, floor_data: dict[str, Any]) -> None:
    """Draw a clean schematic F-Block floor layout (or load custom PNG if available)."""
    custom_bg = Path(f"assets/floorplans/floor_{floor_code.lower()}.png")
    if custom_bg.exists():
        img = Image.open(custom_bg)
        ax.imshow(img, extent=[0, 100, 0, 100], aspect="auto", zorder=0)
        return

    # Outer building footprint
    ax.set_facecolor("#f8fafc")
    outer = patches.FancyBboxPatch(
        (5, 8),
        90,
        84,
        boxstyle="round,pad=1.2",
        linewidth=1.8,
        edgecolor="#334155",
        facecolor="#ffffff",
        zorder=0,
    )
    ax.add_patch(outer)

    if floor_code == "G":
        # Ground floor: Lobby hall, Cafe wing, North/South stairwells
        lobby_box = patches.FancyBboxPatch(
            (36, 36), 28, 28, boxstyle="round,pad=1.0",
            linewidth=1.2, edgecolor="#94a3b8", facecolor="#e2e8f0", zorder=1
        )
        cafe_box = patches.FancyBboxPatch(
            (10, 16), 24, 30, boxstyle="round,pad=1.0",
            linewidth=1.2, edgecolor="#f59e0b", facecolor="#fef3c7", zorder=1
        )
        ax.add_patch(lobby_box)
        ax.add_patch(cafe_box)
    else:
        # Upper floors (F1, F2, F3): Twin vertical corridors + twin central cross-junctions
        west_cor = patches.FancyBboxPatch(
            (11, 16), 14, 68, boxstyle="round,pad=0.6",
            linewidth=1.2, edgecolor="#94a3b8", facecolor="#f1f5f9", zorder=1
        )
        east_cor = patches.FancyBboxPatch(
            (75, 16), 14, 68, boxstyle="round,pad=0.6",
            linewidth=1.2, edgecolor="#94a3b8", facecolor="#f1f5f9", zorder=1
        )
        north_jct = patches.FancyBboxPatch(
            (25, 59), 50, 10, boxstyle="round,pad=0.4",
            linewidth=1.0, edgecolor="#cbd5e1", facecolor="#eef2ff", zorder=1
        )
        south_jct = patches.FancyBboxPatch(
            (25, 31), 50, 10, boxstyle="round,pad=0.4",
            linewidth=1.0, edgecolor="#cbd5e1", facecolor="#eef2ff", zorder=1
        )
        top_link = patches.Rectangle((25, 81), 50, 9, linewidth=0.8, edgecolor="#cbd5e1", facecolor="#f1f5f9", zorder=1)
        bot_link = patches.Rectangle((25, 10), 50, 9, linewidth=0.8, edgecolor="#cbd5e1", facecolor="#f1f5f9", zorder=1)
        for p in (west_cor, east_cor, north_jct, south_jct, top_link, bot_link):
            ax.add_patch(p)

    # Draw subtle walkway graph edges
    nodes = floor_data["nodes"]
    for u, v, _ in floor_data["edges"]:
        x1, y1 = nodes[u]["pos"]
        x2, y2 = nodes[v]["pos"]
        ax.plot([x1, x2], [y1, y2], color="#cbd5e1", linewidth=2.0, linestyle="--", zorder=2)

    # Draw nodes
    for nid, meta in nodes.items():
        x, y = meta["pos"]
        is_stair = meta.get("kind") == "stairwell"
        face = "#dbeafe" if is_stair else "#ffffff"
        edge = "#2563eb" if is_stair else "#475569"
        ax.scatter([x], [y], s=180, color=face, edgecolors=edge, linewidths=1.5, zorder=3)
        short_lbl = meta["label"].split("(")[0].strip()
        offset_y = -6.0 if y > 80 else (5.5 if y < 20 else 5.0)
        ax.text(
            x,
            y + offset_y,
            short_lbl,
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="#1e293b",
            zorder=6,
        )

    # Subtle POI callouts
    for cx, cy, txt in FLOOR_CALLOUTS.get(floor_code, []):
        ax.text(
            cx,
            cy,
            txt,
            ha="center",
            va="center",
            fontsize=6.8,
            color="#475569",
            style="italic",
            zorder=5,
        )


def render_route_figure(
    navigator: CampusNavigator,
    route: dict[str, Any],
    start_label: str | None = None,
    end_label: str | None = None,
    save_path: str | Path | None = None,
) -> bytes:
    """Render side-by-side floor plans for active floors along a route with arrows & pins."""
    path: list[str] = route["path"]
    start_node = route["start_node"]
    end_node = route["end_node"]
    start_floor = navigator.node_info[start_node]["floor"]
    end_floor = navigator.node_info[end_node]["floor"]

    # Skip intermediate pass-through stairwell floors that have no horizontal movement
    active_floors: list[str] = []
    for fl in route["floors_visited"]:
        has_walk = any(
            navigator.node_info[path[i]]["floor"] == fl
            and navigator.node_info[path[i + 1]]["floor"] == fl
            for i in range(len(path) - 1)
        )
        if fl in (start_floor, end_floor) or has_walk:
            if fl not in active_floors:
                active_floors.append(fl)

    # Map floor transitions directly between active floors (e.g., G -> F3)
    transitions: list[tuple[str, str, str, str]] = []  # (from_fl, from_node, to_fl, to_node)
    i = 0
    while i < len(path) - 1:
        u_fl = navigator.node_info[path[i]]["floor"]
        v_fl = navigator.node_info[path[i + 1]]["floor"]
        if u_fl != v_fl:
            j = i + 1
            while j < len(path) - 1 and navigator.node_info[path[j]]["floor"] not in active_floors:
                j += 1
            transitions.append((u_fl, path[i], navigator.node_info[path[j]]["floor"], path[j]))
            i = j
        else:
            i += 1

    n_panels = len(active_floors)
    fig, axes = plt.subplots(1, n_panels, figsize=(6.0 * n_panels, 5.6), squeeze=False)
    axes_flat = axes[0]

    for idx, fl_code in enumerate(active_floors):
        ax = axes_flat[idx]
        fl_data = navigator.floors[fl_code]
        _draw_architectural_base(ax, fl_code, fl_data)

        # Draw directional route arrows for segments staying on this floor
        for k in range(len(path) - 1):
            u, v = path[k], path[k + 1]
            u_info = navigator.node_info[u]
            v_info = navigator.node_info[v]
            if u_info["floor"] == fl_code and v_info["floor"] == fl_code:
                x1, y1 = u_info["pos"]
                x2, y2 = v_info["pos"]
                ax.annotate(
                    "",
                    xy=(x2, y2),
                    xytext=(x1, y1),
                    arrowprops=dict(
                        arrowstyle="-|>,head_length=0.8,head_width=0.45",
                        color="#2563eb",
                        lw=3.2,
                        shrinkA=9,
                        shrinkB=9,
                    ),
                    zorder=7,
                )

        # Highlight floor-transition points (stairwell entry/exit)
        for from_fl, from_node, to_fl, to_node in transitions:
            if from_fl == fl_code:
                x, y = navigator.node_info[from_node]["pos"]
                ax.scatter([x], [y], s=280, color="#f59e0b", edgecolors="#78350f", linewidths=2, zorder=8)
                ax.text(
                    x + 4,
                    y - 1.5,
                    f"Go -> {to_fl}",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#92400e",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#fef3c7", ec="#f59e0b"),
                    zorder=10,
                )
            elif to_fl == fl_code:
                x, y = navigator.node_info[to_node]["pos"]
                ax.scatter([x], [y], s=280, color="#f59e0b", edgecolors="#78350f", linewidths=2, zorder=8)
                ax.text(
                    x + 4,
                    y - 1.5,
                    f"From {from_fl}",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#92400e",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#fef3c7", ec="#f59e0b"),
                    zorder=10,
                )

        # Highlight Start (green) and End (red) pins
        if start_floor == fl_code:
            sx, sy = navigator.node_info[start_node]["pos"]
            ax.scatter([sx], [sy], s=360, color="#16a34a", edgecolors="#ffffff", linewidths=2.2, zorder=9)
            tag = f"START: {start_label}" if start_label else "START"
            ax.text(
                sx,
                sy - 9.5 if sy > 55 else sy + 10.5,
                tag,
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="#ffffff",
                bbox=dict(boxstyle="round,pad=0.3", fc="#16a34a", ec="#14532d"),
                zorder=11,
            )

        if end_floor == fl_code:
            ex, ey = navigator.node_info[end_node]["pos"]
            ax.scatter([ex], [ey], s=360, color="#dc2626", edgecolors="#ffffff", linewidths=2.2, zorder=9)
            tag = f"END: {end_label}" if end_label else "END"
            y_shift = -9.5 if (end_node == start_node and ey <= 55) else (-9.5 if ey > 55 else 10.5)
            ax.text(
                ex,
                ey + y_shift,
                tag,
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="#ffffff",
                bbox=dict(boxstyle="round,pad=0.3", fc="#dc2626", ec="#7f1d1d"),
                zorder=11,
            )

        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Step {idx + 1}: {fl_data['name']}", fontsize=11, fontweight="bold", color="#0f172a", pad=8)

    fig.suptitle("CampusNav — F-Block Route Map (N ↑)", fontsize=13, fontweight="bold", color="#0f172a")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    png_bytes = buf.getvalue()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        Path(save_path).write_bytes(png_bytes)

    return png_bytes


def render_route_base64(
    navigator: CampusNavigator,
    route: dict[str, Any],
    start_label: str | None = None,
    end_label: str | None = None,
) -> str:
    """Return rendered route floor plan PNG as a base64 data URI string."""
    png = render_route_figure(navigator, route, start_label=start_label, end_label=end_label)
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")
