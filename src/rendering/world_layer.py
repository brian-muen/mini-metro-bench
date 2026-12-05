"""World-layer painter shared by fixed-screen and projected-world views."""

from .flexible_draw import _call_flexibly
from .terrain_renderer import draw_crossings, draw_terrain


def draw_world_layer(self, surface, state, alpha=1.0, reduced_motion=False):
    # Paint the map's terrain (river bands) UNDER the network for every consumer
    # (human loop, RL pixels, tests). No rivers (CLASSIC) or an attr-less state
    # paints nothing, so the CLASSIC frame stays byte-identical (D-034).
    draw_terrain(surface, getattr(state, "map_definition", None))
    paths = tuple(getattr(state, "paths", ()))
    layouts = _call_flexibly(
        self.network_renderer.draw,
        surface,
        paths,
        stations=tuple(getattr(state, "stations", ())),
    )
    # Each line's water crossings as dashed double rails, ON TOP of the lines
    # (trains then pass over them). CLASSIC (no rivers) draws nothing (GM-09c).
    draw_crossings(
        surface,
        getattr(state, "map_definition", None),
        paths,
        layouts,
        getattr(getattr(self.network_renderer, "style", None), "stroke_width", None),
    )
    layouts_by_path_id = {layout.path_id: layout for layout in layouts}
    paths_by_id = {str(getattr(path, "id", id(path))): path for path in paths}
    current_time_ms = int(getattr(state, "time_ms", 0))
    # Under the overcrowding rule the station ring is the warning and a single
    # passenger's wait no longer matters, so passengers stop blinking for it.
    overcrowding = getattr(state, "game_over_rule", None) == "overcrowding"
    max_wait_ms = (
        None if overcrowding else getattr(state, "passenger_max_wait_time_ms", None)
    )
    overcrowding_limit_ms = (
        getattr(state, "station_overcrowding_limit_ms", None) if overcrowding else None
    )
    self._draw_redraw_preview(surface, state, paths, layouts)
    handles, selected_handle, handle_invalid = self._path_handle_frame(
        state, paths, surface.get_size()
    )
    if handles:
        self.path_handle_renderer.draw_leaders(surface, handles)

    for station in getattr(state, "stations", ()):
        _call_flexibly(
            station.draw,
            surface,
            current_time_ms=current_time_ms,
            passenger_max_wait_time_ms=max_wait_ms,
            overcrowding_limit_ms=overcrowding_limit_ms,
            resources=self.resources,
            reduced_motion=reduced_motion,
        )

    for metro in getattr(state, "metros", ()):
        path_id = str(getattr(metro, "path_id", ""))
        path = paths_by_id.get(path_id)
        layout = layouts_by_path_id.get(path_id)
        if path is None or layout is None:
            _call_flexibly(
                metro.draw,
                surface,
                current_time_ms=current_time_ms,
                passenger_max_wait_time_ms=max_wait_ms,
                resources=self.resources,
                reduced_motion=reduced_motion,
            )
            continue
        pose = self.interpolator.pose_for(path, metro, layout, alpha)
        carriage_poses = self.interpolator.poses_for_consist(
            path,
            metro,
            layout,
            alpha,
        )
        self._draw_metro(
            surface,
            metro,
            pose,
            carriage_poses,
            current_time_ms,
            max_wait_ms,
        )

    if handles:
        self.path_handle_renderer.draw_markers(
            surface,
            handles,
            selected=selected_handle,
            invalid=handle_invalid,
        )
