"""Minimal Mini Metro HUD, drawn procedurally with pygame primitives.

Top right: spendable line credits (coin; absent without a currency), delivered passengers (walking
figure), the weekday, and a week clock dial. Bottom bar, left of the line
buttons: available locomotives and carriages as icons in grey discs with their
counts, plus available tunnels right of the line buttons on water maps. The HUD
is non-interactive and reads the render state duck-typed.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import pygame

from .palette import (
    HUD_CLOCK_RADIUS,
    HUD_FONT_SIZE,
    HUD_ICON_DISC,
    HUD_ICON_GLYPH,
    HUD_MARGIN,
    HUD_SMALL_FONT_SIZE,
)
from .theme import active

DAY_NAMES = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
_ITEM_GAP = 14
_GROUP_GAP = 44
_ICON_RADIUS = 24
_WALKER_HEIGHT = 40
_COIN_RADIUS = 11
_STEPS_PER_SECOND = 60

FontFactory = Callable[[int], Any]


def week_progress(state: Any) -> float:
    """Fraction of the current calendar week elapsed, from the step counter."""

    from config import WEEK_LENGTH_STEPS, framerate

    steps = getattr(state, "steps", None)
    if not isinstance(steps, int):
        steps = int(getattr(state, "time_ms", 0) or 0) * framerate // 1000
    week = getattr(state, "week_length_steps", WEEK_LENGTH_STEPS)
    if not isinstance(week, int):
        week = WEEK_LENGTH_STEPS
    return (steps % week) / week


def day_name(state: Any) -> str:
    return DAY_NAMES[min(6, int(week_progress(state) * 7))]


def draw_walker(surface: pygame.Surface, center: tuple[int, int], height: int) -> None:
    """A striding pedestrian, Mini Metro's 'passengers delivered' mark."""

    x, y = center
    unit = height / 10
    pygame.draw.circle(
        surface,
        active().hud_ink,
        (round(x + unit), round(y - 4 * unit)),
        round(unit * 1.2),
    )
    hip = (x, y + unit)
    neck = (x + unit * 0.6, y - 2.4 * unit)
    width = max(2, round(unit * 1.1))
    for start, end in (
        (neck, hip),
        (hip, (x - 2 * unit, y + 5 * unit)),
        (hip, (x + 2 * unit, y + 5 * unit)),
        ((x + unit * 0.4, y - 1.6 * unit), (x - 2 * unit, y)),
        ((x + unit * 0.4, y - 1.6 * unit), (x + 2.4 * unit, y - 0.4 * unit)),
    ):
        pygame.draw.line(
            surface,
            active().hud_ink,
            (round(start[0]), round(start[1])),
            (round(end[0]), round(end[1])),
            width,
        )


def draw_coin(surface: pygame.Surface, center: tuple[int, int], radius: int) -> None:
    pygame.draw.circle(surface, active().hud_ink, center, radius, max(2, radius // 4))
    pygame.draw.circle(surface, active().hud_ink, center, max(1, radius // 3))


def draw_clock(
    surface: pygame.Surface, center: tuple[int, int], radius: int, progress: float
) -> None:
    """A dark dial with twelve ticks and one hand sweeping once per week."""

    pygame.draw.circle(surface, active().hud_ink, center, radius)
    for tick in range(12):
        angle = 2 * math.pi * tick / 12
        inner, outer = radius * 0.72, radius * 0.86
        pygame.draw.line(
            surface,
            HUD_ICON_GLYPH,
            (
                round(center[0] + inner * math.sin(angle)),
                round(center[1] - inner * math.cos(angle)),
            ),
            (
                round(center[0] + outer * math.sin(angle)),
                round(center[1] - outer * math.cos(angle)),
            ),
            2,
        )
    angle = 2 * math.pi * progress
    hand = radius * 0.62
    pygame.draw.line(
        surface,
        HUD_ICON_GLYPH,
        center,
        (
            round(center[0] + hand * math.sin(angle)),
            round(center[1] - hand * math.cos(angle)),
        ),
        3,
    )


def _draw_locomotive(
    surface: pygame.Surface, center: tuple[int, int], radius: int
) -> None:
    x, y = center
    unit = radius / 10
    body = pygame.Rect(
        round(x - 6 * unit), round(y - 3 * unit), round(12 * unit), round(6 * unit)
    )
    cab = pygame.Rect(
        round(x + 1 * unit), round(y - 6 * unit), round(5 * unit), round(4 * unit)
    )
    pygame.draw.rect(surface, HUD_ICON_GLYPH, body, border_radius=max(1, round(unit)))
    pygame.draw.rect(surface, HUD_ICON_GLYPH, cab, border_radius=max(1, round(unit)))
    for wheel_x in (-3.5, 3.5):
        pygame.draw.circle(
            surface,
            HUD_ICON_GLYPH,
            (round(x + wheel_x * unit), round(y + 4.5 * unit)),
            max(1, round(1.6 * unit)),
        )


def _draw_carriage(
    surface: pygame.Surface, center: tuple[int, int], radius: int
) -> None:
    x, y = center
    unit = radius / 10
    body = pygame.Rect(
        round(x - 6.5 * unit), round(y - 4.5 * unit), round(13 * unit), round(8 * unit)
    )
    pygame.draw.rect(
        surface, HUD_ICON_GLYPH, body, border_radius=max(1, round(1.5 * unit))
    )
    for window_x in (-4.5, -1, 2.5):
        window = pygame.Rect(
            round(x + window_x * unit),
            round(y - 3 * unit),
            round(2.5 * unit),
            round(2.5 * unit),
        )
        pygame.draw.rect(surface, HUD_ICON_DISC, window)
    for wheel_x in (-3.5, 3.5):
        pygame.draw.circle(
            surface,
            HUD_ICON_GLYPH,
            (round(x + wheel_x * unit), round(y + 4.5 * unit)),
            max(1, round(1.4 * unit)),
        )


def _draw_tunnel(surface: pygame.Surface, center: tuple[int, int], radius: int) -> None:
    x, y = center
    unit = radius / 10
    deck = pygame.Rect(
        round(x - 7 * unit), round(y - 3 * unit), round(14 * unit), round(2 * unit)
    )
    pygame.draw.rect(surface, HUD_ICON_GLYPH, deck)
    for post_x in (-6, -2, 2, 6):
        pygame.draw.line(
            surface,
            HUD_ICON_GLYPH,
            (round(x + post_x * unit), round(y - 1 * unit)),
            (round(x + post_x * unit), round(y + 5 * unit)),
            max(2, round(1.2 * unit)),
        )


ICON_PAINTERS = {
    "locomotives": _draw_locomotive,
    "carriages": _draw_carriage,
    "tunnels": _draw_tunnel,
}


def _top_right_layout(
    surface_width: int, day_width: int, count_width: int, credits_width: int
) -> dict[str, int]:
    """Right-to-left x anchors of the top-right group for the given text widths.

    Shared by the painter (measured widths) and the handle-exclusion footprint
    (budgeted widths), so both always agree on where each item sits.
    """

    right = surface_width - HUD_MARGIN
    layout = {"right": right, "clock": right - HUD_CLOCK_RADIUS}
    right -= 2 * HUD_CLOCK_RADIUS + _ITEM_GAP
    layout["day"] = right
    right -= day_width + _GROUP_GAP
    layout["walker"] = right - _WALKER_HEIGHT // 4
    right -= _WALKER_HEIGHT // 2 + _ITEM_GAP
    layout["count"] = right
    right -= count_width + _GROUP_GAP
    layout["credits"] = right
    right -= credits_width + _ITEM_GAP
    layout["coin"] = right - _COIN_RADIUS
    layout["left"] = right - 2 * _COIN_RADIUS
    return layout


def draw_top_right(
    surface: pygame.Surface,
    font: FontFactory,
    *,
    deliveries: Any,
    line_credits: Any,
    state: Any,
) -> None:
    """Right-aligned: [coin credits]  [deliveries walker]  [DAY clock].

    ``line_credits=None`` (a ruleset with no currency) leaves out the coin and its count;
    the other items keep their places, so the handle-exclusion footprint stays valid.
    """

    cy = HUD_MARGIN + HUD_CLOCK_RADIUS
    big = font(HUD_FONT_SIZE)
    small = font(HUD_SMALL_FONT_SIZE)
    day = big.render(day_name(state), True, active().hud_ink)
    count = big.render(str(deliveries), True, active().hud_ink)
    credits = small.render(
        "" if line_credits is None else str(line_credits), True, active().hud_muted
    )
    x = _top_right_layout(
        surface.get_width(), day.get_width(), count.get_width(), credits.get_width()
    )
    draw_clock(surface, (x["clock"], cy), HUD_CLOCK_RADIUS, week_progress(state))
    surface.blit(day, day.get_rect(midright=(x["day"], cy)))
    draw_walker(surface, (x["walker"], cy), _WALKER_HEIGHT)
    surface.blit(count, count.get_rect(midright=(x["count"], cy)))
    if line_credits is not None:
        surface.blit(credits, credits.get_rect(midright=(x["credits"], cy)))
        draw_coin(surface, (x["coin"], cy), _COIN_RADIUS)


def draw_resource_icon(
    surface: pygame.Surface,
    font: FontFactory,
    kind: str,
    center: tuple[int, int],
    count: Any,
) -> None:
    pygame.draw.circle(surface, HUD_ICON_DISC, center, _ICON_RADIUS)
    ICON_PAINTERS[kind](surface, center, _ICON_RADIUS)
    label = font(HUD_SMALL_FONT_SIZE).render(str(count), True, active().hud_muted)
    surface.blit(label, label.get_rect(midleft=_icon_label_anchor(center)))


def _icon_label_anchor(center: tuple[int, int]) -> tuple[int, int]:
    return (center[0] + _ICON_RADIUS + 3, center[1] - _ICON_RADIUS + 4)


def bottom_icon_centers(
    surface_size: tuple[int, int], path_buttons: tuple[Any, ...]
) -> dict[str, tuple[int, int]]:
    """Icon centres flanking the line buttons, clear of their fleet controls."""

    from config import button_size, path_button_buffer, path_button_dist_to_bottom

    step = path_button_buffer + 2 * button_size
    positions = [getattr(button, "position", None) for button in path_buttons]
    xs = [float(p.left) for p in positions if p is not None]
    y = (
        round(float(positions[0].top))
        if xs and positions[0] is not None
        else surface_size[1] - path_button_dist_to_bottom
    )
    left = min(xs) if xs else surface_size[0] / 2
    right = max(xs) if xs else surface_size[0] / 2
    return {
        "locomotives": (round(left - 2.5 * step), y),
        "carriages": (round(left - 1.5 * step), y),
        "tunnels": (round(right + 1.5 * step), y),
    }


# Text budgets the handle-exclusion footprint reserves. The bundled Lato draws
# digits at a fixed advance, so these cover every value up to the digit budget
# (test_gm06a_inventory_rendering proves it exhaustively); larger values would
# spill past the footprint but stay legible.
HUD_DELIVERY_DIGITS = 5
HUD_CREDIT_DIGITS = 4
HUD_ICON_COUNT_DIGITS = 3
_BIG_DIGIT_WIDTH = 27
_SMALL_DIGIT_WIDTH = 19
_DAY_WIDTH = 114
_BIG_TEXT_HEIGHT = 56
_SMALL_TEXT_HEIGHT = 39

Rect = tuple[int, int, int, int]


def top_right_footprint(surface_width: int) -> Rect:
    """(left, top, right, bottom) bounding the whole top-right group."""

    x = _top_right_layout(
        surface_width,
        _DAY_WIDTH,
        HUD_DELIVERY_DIGITS * _BIG_DIGIT_WIDTH,
        HUD_CREDIT_DIGITS * _SMALL_DIGIT_WIDTH,
    )
    cy = HUD_MARGIN + HUD_CLOCK_RADIUS
    half = max(HUD_CLOCK_RADIUS, _BIG_TEXT_HEIGHT // 2 + 1)
    return (x["left"], cy - half, x["right"], cy + half)


def resource_icon_footprint(center: tuple[int, int]) -> Rect:
    """(left, top, right, bottom) bounding one icon disc and its count label."""

    label_x, label_y = _icon_label_anchor(center)
    half = _SMALL_TEXT_HEIGHT // 2 + 1
    return (
        center[0] - _ICON_RADIUS,
        min(center[1] - _ICON_RADIUS, label_y - half),
        max(
            center[0] + _ICON_RADIUS,
            label_x + HUD_ICON_COUNT_DIGITS * _SMALL_DIGIT_WIDTH,
        ),
        max(center[1] + _ICON_RADIUS, label_y + half),
    )


def hud_footprints(
    surface_size: tuple[int, int], path_buttons: tuple[Any, ...]
) -> tuple[Rect, ...]:
    """Every HUD region route-edit handles must stay clear of.

    The tunnel icon is reserved even on maps without water so the footprint,
    and therefore handle placement, does not depend on the map.
    """

    centers = bottom_icon_centers(surface_size, path_buttons)
    return (
        top_right_footprint(int(surface_size[0])),
        *(
            resource_icon_footprint(centers[kind])
            for kind in ("locomotives", "carriages", "tunnels")
        ),
    )
