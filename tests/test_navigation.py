"""Tests for F-Block navigation graph, room directory, and floor plan rendering."""

from src.navigation.floorplan import render_route_figure
from src.navigation.graph import CampusNavigator


def test_lobby_stairs_used_for_cafe_to_hod():
    nav = CampusNavigator()
    route = nav.shortest_path(nav.resolve_room("G", "Cafe"), nav.resolve_room("F1", "HOD Office"))
    assert route["path"] == ["f_g_cafe", "f_g_lobby", "f_f1_south_junction"]
    assert any("Lobby Stairs" in step for step in route["instructions"])


def test_cafe_cannot_reach_north_stairwell_directly():
    nav = CampusNavigator()
    route = nav.shortest_path(
        nav.resolve_room("G", "Cafe"),
        nav.resolve_room("G", "North Stairwell / North Exit"),
    )
    assert "f_g_lobby" in route["path"]


def test_multi_floor_route_and_floorplan_png():
    nav = CampusNavigator()
    route = nav.shortest_path(nav.resolve_room("G", "Cafe"), nav.resolve_room("F3", "Lab 15"))
    assert route["path"][0] == "f_g_cafe"
    assert route["path"][-1] == "f_f3_east_corridor"
    png = render_route_figure(nav, route, start_label="Cafe", end_label="Lab 15")
    assert png.startswith(b"\x89PNG")


def test_room_corrections_and_washrooms():
    nav = CampusNavigator()
    assert nav.resolve_room("F2", "Assistant's Office") == "f_f2_north_stairwell"
    assert nav.resolve_room("F3", "Lab 18") == "f_f3_north_stairwell"
    assert nav.resolve_room("F1", "Male Washroom (Staff Only - F1 South)") == "f_f1_south_stairwell"
    assert nav.resolve_room("F1", "Female Washroom (Staff Only - F1 North)") == "f_f1_north_stairwell"
