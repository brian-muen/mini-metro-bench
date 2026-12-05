from __future__ import annotations

from functools import lru_cache
from typing import Any

import pygame

from .consist_layout import consist_passenger_slices
from .flexible_draw import _call_flexibly
from .hud_renderer import bottom_icon_centers, draw_resource_icon, draw_top_right
from .interpolation import MetroInterpolator
from .layout import MetroPose
from .network_renderer import NetworkRenderer
from .path_handle_renderer import PathHandleRenderer, removal_on_layout
from .resources import BUNDLED_FONT_PATH, LazyRenderResources

__all__ = ["BUNDLED_FONT_PATH", "GameRenderer", "LazyRenderResources"]


def _config() -> Any:
    import config

    return config


@lru_cache(maxsize=1)
def _path_handle_api() -> tuple[Any, Any]:
    if __package__ == "src.rendering":
        from ..path_handles import PathHandleEdit, build_path_handles_for_state
    else:
        from path_handles import PathHandleEdit, build_path_handles_for_state

    return PathHandleEdit, build_path_handles_for_state


class GameRenderer:
    """Compose the full game frame in a stable painter's order."""

    def __init__(
        self,
        network_renderer: Any | None = None,
        resources: LazyRenderResources | None = None,
        interpolator: MetroInterpolator | None = None,
        path_handle_renderer: Any | None = None,
    ) -> None:
        """``toolbar`` (True by default) draws the bottom toolbar: the line buttons,
        the locomotive, carriage and tunnel counters and the speed buttons that share
        that row; frames rendered for watching turn it off."""
        self.toolbar = True
        self.network_renderer = network_renderer or NetworkRenderer()
        self.resources = resources or LazyRenderResources()
        self.interpolator = interpolator or MetroInterpolator()
        self.path_handle_renderer = path_handle_renderer or PathHandleRenderer()

    def before_step(self, state: Any) -> None:
        self.interpolator.before_step(state)

    def after_step(self, state: Any) -> None:
        self.interpolator.after_step(state)

    def clear_interpolation(self) -> None:
        self.interpolator.clear()

    def draw(
        self,
        surface: pygame.Surface,
        state: Any,
        alpha: float = 1.0,
        reduced_motion: bool = False,
        world: Any = None,
    ) -> None:
        """Draw network, entities, controls, text, then modal overlay.

        ``world``, when given, is called as ``world(surface, state, alpha,
        reduced_motion)`` in place of the software world layer (terrain, network,
        stations and trains, through the camera on a world-layout map), so another
        renderer can draw the world under this one's controls and HUD.

        ``reduced_motion`` (D-029) holds the passenger-warning and unlock blinks
        steady and suppresses one-shot snap blips; it defaults False and every
        False path is byte-identical to pre-GM-08a output. It is stashed for the
        _draw_metro/_draw_buttons helpers and passed to the entity draws through
        the kwarg-filtering _call_flexibly boundary.
        """

        from dataclasses import replace

        from .theme import REPO, theme_for, using

        theme = theme_for(getattr(state, "map_definition", None))
        if theme is REPO:
            self._draw_frame(surface, state, alpha, reduced_motion, world)
            return
        surface.fill(theme.background)
        style = self.network_renderer.style
        self.network_renderer.style = replace(
            style, halo_color=(*theme.background, 255)
        )
        try:
            with using(theme):
                self._draw_frame(surface, state, alpha, reduced_motion, world)
        finally:
            self.network_renderer.style = style

    def _draw_frame(self, surface, state, alpha, reduced_motion, world=None):
        self._reduced_motion = reduced_motion
        if world is not None:
            world(surface, state, alpha, reduced_motion)
        elif getattr(getattr(state, "map_definition", None), "world_layout", False):
            from .world_camera import draw_world

            draw_world(
                surface,
                state,
                lambda canvas, host: self._draw_world(
                    canvas, host, alpha, reduced_motion
                ),
            )
        else:
            self._draw_world(surface, state, alpha, reduced_motion)
        current_time_ms = int(getattr(state, "time_ms", 0))
        self._draw_buttons(surface, state, current_time_ms)
        self._draw_hud(surface, state)
        if bool(getattr(state, "is_game_over", False)):
            self._draw_game_over(surface, state)

    def _draw_world(self, surface, state, alpha=1.0, reduced_motion=False):
        from .world_layer import draw_world_layer

        draw_world_layer(self, surface, state, alpha, reduced_motion)

    def _draw_redraw_preview(
        self,
        surface: pygame.Surface,
        state: Any,
        paths: tuple[Any, ...],
        layouts: tuple[Any, ...],
    ) -> None:
        redraw = getattr(state, "path_redraw", None)
        target = getattr(redraw, "path", None)
        clear_preview = getattr(self.network_renderer, "clear_preview_cache", None)
        if redraw is None or target is None:
            if callable(clear_preview):
                clear_preview()
            return
        selected_layout = next(
            (layout for path, layout in zip(paths, layouts) if path is target),
            None,
        )
        draw_preview = getattr(self.network_renderer, "draw_preview", None)
        if selected_layout is None or not callable(draw_preview):
            if callable(clear_preview):
                clear_preview()
            return
        edit = getattr(redraw, "handle_edit", None)
        preview = getattr(edit, "preview_spec", None)
        preview_stations = (
            getattr(preview, "stations", ())
            if preview is not None
            else getattr(redraw, "stations", ())
        )
        preview_loop = (
            bool(getattr(preview, "loop", False))
            if preview is not None
            else bool(getattr(redraw, "loop", False))
        )
        preview_point = (
            getattr(preview, "temp_point", None)
            if preview is not None
            else getattr(redraw, "temp_point", None)
        )
        preview_invalid = (
            bool(getattr(preview, "invalid", False))
            if preview is not None
            else bool(getattr(redraw, "invalid", False))
        )
        _call_flexibly(
            draw_preview,
            surface,
            path_id=selected_layout.path_id,
            color=selected_layout.color,
            stations=preview_stations,
            order=selected_layout.order,
            loop=preview_loop,
            temp_point=preview_point,
            temp_insertion_index=getattr(preview, "temp_insertion_index", None),
            invalid=preview_invalid,
            line_geometry=getattr(target, "line_geometry", "straight"),
        )
        removal = removal_on_layout(
            target,
            selected_layout,
            getattr(preview, "removal_segment", ()),
        )
        if removal is not None:
            self.path_handle_renderer.draw_shortening_removal(
                surface,
                removal,
                color=selected_layout.color,
                invalid=preview_invalid,
            )

    @staticmethod
    def _selected_path(state: Any, paths: tuple[Any, ...]) -> Any | None:
        path_handle_edit, _ = _path_handle_api()
        redraw = getattr(state, "path_redraw", None)
        edit = getattr(redraw, "handle_edit", None)
        if isinstance(edit, path_handle_edit):
            path = edit.path
            return path if sum(candidate is path for candidate in paths) == 1 else None
        selection = getattr(state, "path_edit_selection", None)
        resolve = getattr(selection, "resolve", None)
        if callable(resolve):
            return resolve(paths)
        path = getattr(redraw, "path", None)
        return path if sum(candidate is path for candidate in paths) == 1 else None

    def _path_handle_frame(
        self,
        state: Any,
        paths: tuple[Any, ...],
        viewport_size: tuple[int, int],
    ) -> tuple[tuple[Any, ...], Any | None, bool]:
        path_handle_edit, build_path_handles_for_state = _path_handle_api()
        redraw = getattr(state, "path_redraw", None)
        edit = getattr(redraw, "handle_edit", None)
        selection = getattr(state, "path_edit_selection", None)
        if not isinstance(edit, path_handle_edit) and not callable(
            getattr(selection, "resolve", None)
        ):
            return (), None, False
        path = self._selected_path(state, paths)
        if path is None:
            return (), None, False
        try:
            handles = tuple(
                build_path_handles_for_state(
                    state,
                    path,
                    viewport_size=viewport_size,
                )
            )
        except AttributeError, IndexError, TypeError, ValueError:
            return (), None, False
        if not isinstance(edit, path_handle_edit):
            return handles, None, False
        selected = next(
            (
                handle
                for handle in handles
                if handle.kind == edit.kind and handle.slot == edit.slot
            ),
            None,
        )
        invalid = bool(getattr(getattr(edit, "preview_spec", None), "invalid", False))
        return handles, selected, invalid

    def _draw_metro(
        self,
        surface: pygame.Surface,
        metro: Any,
        pose: MetroPose,
        carriage_poses: tuple[MetroPose, ...],
        current_time_ms: int,
        max_wait_ms: int | None,
    ) -> None:
        queued = bool(getattr(metro, "is_unassignment_queued", False))
        line_color = getattr(getattr(metro, "shape", None), "color", None)
        poses = (pose, *carriage_poses)
        for (body, passengers), body_pose in zip(
            consist_passenger_slices(metro), poses
        ):
            _call_flexibly(
                body.draw,
                surface,
                passengers=passengers,
                display_position=body_pose.position,
                rotation_degrees=body_pose.heading_degrees,
                current_time_ms=current_time_ms,
                passenger_max_wait_time_ms=max_wait_ms,
                is_unassignment_queued=queued,
                line_color=line_color,
                resources=self.resources,
                reduced_motion=self._reduced_motion,
            )

    def _draw_buttons(
        self, surface: pygame.Surface, state: Any, current_time_ms: int
    ) -> None:
        redraw = getattr(state, "path_redraw", None)
        paths = tuple(getattr(state, "paths", ()))
        selected_path = self._selected_path(state, paths)
        preview = getattr(getattr(redraw, "handle_edit", None), "preview_spec", None)
        redraw_invalid = bool(
            getattr(preview, "invalid", False)
            if preview is not None
            else getattr(redraw, "invalid", False)
        )
        path_buttons = tuple(getattr(state, "path_buttons", ()))
        path_button_indexes = {
            id(button): index for index, button in enumerate(path_buttons)
        }
        speed_buttons = {id(button) for button in getattr(state, "speed_buttons", ())}
        # The fork's speed buttons sit in the same bottom row, so they go with it.
        toolbar_groups = (
            "path_buttons",
            "fleet_buttons",
            "carriage_buttons",
            "speed_buttons",
        )
        toolbar_buttons = (
            set()
            if self.toolbar
            else {
                id(button)
                for group in toolbar_groups
                for button in getattr(state, group, ())
            }
        )
        for button in getattr(state, "buttons", ()):
            if id(button) in toolbar_buttons:
                continue
            kwargs: dict[str, Any] = {
                "current_time_ms": current_time_ms,
                "resources": self.resources,
                "state": state,
                "reduced_motion": self._reduced_motion,
            }
            path_button_index = path_button_indexes.get(id(button))
            if path_button_index is not None:
                is_selected = (
                    selected_path is not None
                    and getattr(button, "path", None) is selected_path
                )
                kwargs["is_selected"] = is_selected
                kwargs["is_invalid"] = bool(is_selected and redraw_invalid)
                price_method = getattr(
                    state, "get_purchase_price_for_path_button_idx", None
                )
                affordable_method = getattr(state, "can_purchase_path_button_idx", None)
                kwargs["locked_purchase_price"] = (
                    price_method(path_button_index) if callable(price_method) else None
                )
                kwargs["locked_purchase_affordable"] = bool(
                    affordable_method(path_button_index)
                    if callable(affordable_method)
                    else False
                )
                if (
                    bool(getattr(button, "is_locked", False))
                    and bool(getattr(button, "show_cross", False))
                    and kwargs["locked_purchase_price"] is not None
                ):
                    kwargs["buy_text_font"] = self.resources.font(
                        None, _config().path_button_buy_text_font_size
                    )
            elif id(button) in speed_buttons:
                active_method = getattr(state, "is_speed_button_active", None)
                kwargs["is_active"] = bool(
                    active_method(button.action) if callable(active_method) else False
                )
            _call_flexibly(button.draw, surface, **kwargs)

    @staticmethod
    def _metric(state: Any, canonical_name: str, legacy_name: str) -> Any:
        if hasattr(state, canonical_name):
            return getattr(state, canonical_name)
        return getattr(state, legacy_name, 0)

    @classmethod
    def _line_credits(cls, state: Any) -> Any:  # None: the ruleset has no currency
        if getattr(getattr(state, "ruleset", None), "currency", True) is False:
            return None
        return cls._metric(state, "line_credits", "score")

    @staticmethod
    def _availability(state: Any, resource: str) -> Any:
        missing = object()
        available = getattr(state, f"available_{resource}", missing)
        if available is not missing:
            return available
        total_name = "num_metros" if resource == "locomotives" else "num_carriages"
        total = getattr(state, total_name, missing)
        metros = getattr(state, "metros", missing)
        if total is missing or metros is missing:
            return 0
        assigned = len(metros)
        if resource == "carriages":
            assigned = sum(len(getattr(metro, "carriages", ())) for metro in metros)
        return max(0, total - assigned)

    def _draw_hud(self, surface: pygame.Surface, state: Any) -> None:
        def font(size: int) -> Any:
            return self.resources.font(None, size)

        draw_top_right(
            surface,
            font,
            deliveries=self._metric(state, "deliveries", "total_travels_handled"),
            line_credits=self._line_credits(state),
            state=state,
        )
        if not self.toolbar:
            return
        path_buttons = tuple(getattr(state, "path_buttons", ()))
        centers = bottom_icon_centers(surface.get_size(), path_buttons)
        paint = draw_resource_icon
        for kind in ("locomotives", "carriages"):
            paint(surface, font, kind, centers[kind], self._availability(state, kind))
        tunnels = getattr(state, "available_tunnels", None)
        if isinstance(tunnels, int) and not isinstance(tunnels, bool):
            paint(surface, font, "tunnels", centers["tunnels"], tunnels)

    def _draw_score(self, surface: pygame.Surface, state: Any) -> None:
        self._draw_hud(surface, state)

    def _draw_game_over(self, surface: pygame.Surface, state: Any) -> None:
        config = _config()
        width, height = surface.get_size()
        overlay = pygame.Surface((width, height), pygame.SRCALPHA, 32)
        overlay.fill(config.game_over_overlay_color)
        surface.blit(overlay, (0, 0))

        deliveries = self._metric(state, "deliveries", "total_travels_handled")
        line_credits = self._line_credits(state)
        metric_font = self.resources.font(config.font_name, config.hud_font_size)
        metrics = [f"Passengers Delivered: {deliveries}"]
        if line_credits is not None:
            metrics.append(f"Line Credits Remaining: {line_credits}")
        content = (
            self.resources.font(config.font_name, config.game_over_font_size).render(
                "Game Over", True, config.game_over_text_color
            ),
            *(
                metric_font.render(t, True, config.game_over_text_color)
                for t in metrics
            ),
        )
        spacings = (
            config.game_over_title_metric_spacing,
            config.game_over_metric_spacing,
        )[: len(content) - 1]
        restart_rect = getattr(state, "game_over_restart_rect", None)
        content_height = sum(item.get_height() for item in content) + sum(spacings)
        top = max(
            config.game_over_content_top_margin,
            (restart_rect.top if isinstance(restart_rect, pygame.Rect) else height)
            - config.game_over_content_button_gap
            - content_height,
        )
        for index, item in enumerate(content):
            rect = item.get_rect(midtop=(width // 2, top))
            surface.blit(item, rect)
            if index < len(spacings):
                top = rect.bottom + spacings[index]

        hint_font = self.resources.font(
            config.font_name, config.game_over_hint_font_size
        )
        for label, attribute in (
            ("Restart (R)", "game_over_restart_rect"),
            ("Exit (Esc)", "game_over_exit_rect"),
        ):
            prepared_rect = getattr(state, attribute, None)
            if not isinstance(prepared_rect, pygame.Rect):
                continue
            rect = prepared_rect.copy()
            pygame.draw.rect(
                surface, config.game_over_button_color, rect, border_radius=8
            )
            pygame.draw.rect(
                surface,
                config.game_over_button_border_color,
                rect,
                config.game_over_button_border_width,
                border_radius=8,
            )
            text = hint_font.render(label, True, config.game_over_text_color)
            surface.blit(text, text.get_rect(center=rect.center))
