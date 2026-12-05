"""Draw the GPU world into a pygame surface, under the software renderer's HUD.

Saved frames and videos are pygame surfaces drawn by ``GameRenderer``. This module
renders the world (background, water, lines, stations, trains) with ``GPURenderer``
into an offscreen framebuffer of the surface's size, reads it back, and hands
``GameRenderer.draw`` a ``world`` layer that copies it in, so the toolbar, clock and
game-over overlay are still the software renderer's, drawn on top.

A map with water bands (``rivers``: the classic-family river, delta and lake maps)
draws dashed crossing rails the GPU renderer does not have yet, so it keeps the
software world; so does a machine with no OpenGL 3.3 context.
"""

from __future__ import annotations

from typing import Any, Callable

import pygame

_UNAVAILABLE = object()
_shared: Any = None


def supports(host: Any) -> bool:
    """Whether the GPU world draws everything the software one would for ``host``."""

    return not (getattr(getattr(host, "map_definition", None), "rivers", ()) or ())


class OffscreenWorld:
    def __init__(self, ctx: Any) -> None:
        from rendering.gpu.renderer import GPURenderer

        self.ctx = ctx
        self.renderer = GPURenderer(ctx)
        self._fbo: Any = None

    def _framebuffer(self, size: tuple[int, int]) -> Any:
        if self._fbo is None or self._fbo.size != size:
            if self._fbo is not None:
                self._fbo.release()
            self._fbo = self.ctx.simple_framebuffer(size, components=4)
        return self._fbo

    def draw(
        self,
        surface: pygame.Surface,
        host: Any,
        alpha: float = 1.0,
        reduced_motion: bool = False,
        interpolator: Any = None,
    ) -> None:
        """Draw ``host``'s world over all of ``surface``; ``interpolator`` (the
        caller's ``MetroInterpolator``, fed around each step) places the trains."""

        size = surface.get_size()
        # Make this context current: another standalone context made or released
        # since the last draw (another renderer, a test) leaves it non-current, and
        # every buffer or framebuffer call then fails with "cannot create ...".
        with self.ctx:
            fbo = self._framebuffer(size)
            fbo.use()
            if interpolator is not None:
                self.renderer.interpolator = interpolator
            self.renderer.draw(host, size, alpha=alpha, reduced_motion=reduced_motion)
            pixels = fbo.read(components=3)
        # OpenGL rows run bottom-up; pygame's run top-down.
        surface.blit(pygame.image.frombytes(pixels, size, "RGB", True), (0, 0))

    def release(self) -> None:
        with self.ctx:
            if self._fbo is not None:
                self._fbo.release()
                self._fbo = None
            self.renderer.release()


def shared() -> OffscreenWorld | None:
    """One offscreen GPU world per process, or None when OpenGL is unavailable
    (tried once; a headless machine without a GL driver falls back for good)."""

    global _shared
    if _shared is None:
        try:
            import moderngl

            _shared = OffscreenWorld(moderngl.create_standalone_context())
        except Exception:  # no GL driver, no display, or moderngl missing
            _shared = _UNAVAILABLE
    return None if _shared is _UNAVAILABLE else _shared


def world_layer(game_renderer: Any, host: Any) -> Callable[..., None] | None:
    """A ``world`` argument for ``GameRenderer.draw`` drawing ``host`` on the GPU
    with ``game_renderer``'s interpolator, or None to keep the software world."""

    if not supports(host):
        return None
    world = shared()
    if world is None:
        return None

    def draw(surface, state, alpha=1.0, reduced_motion=False) -> None:
        world.draw(
            surface,
            state,
            alpha,
            reduced_motion,
            interpolator=getattr(game_renderer, "interpolator", None),
        )

    return draw
