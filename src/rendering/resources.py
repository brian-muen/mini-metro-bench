"""Renderer-owned pygame resources, created lazily and cached."""

from __future__ import annotations

from pathlib import Path

import pygame

# Lato Regular 1.105, SIL Open Font License 1.1 (see the OFL.txt beside it).
BUNDLED_FONT_PATH = (
    Path(__file__).resolve().parents[1] / "assets" / "fonts" / "Lato-Regular.ttf"
)


class LazyRenderResources:
    """Lazily initialize and retain renderer-owned pygame resources."""

    def __init__(self) -> None:
        self._fonts: dict[tuple[str | None, int], pygame.font.Font] = {}

    @property
    def font_count(self) -> int:
        return len(self._fonts)

    def font(self, name: str | None, size: int) -> pygame.font.Font:
        # Text uses the repo-bundled Lato (OFL) for portable headless rendering,
        # falling back to pygame's default font if the file is missing.
        # A city theme uses its requested typeface when the system has it.
        from .theme import active

        del name
        themed = active().font_path
        key = (themed, int(size))
        font = self._fonts.get(key)
        if font is not None:
            try:
                # A different window may have quit and restarted pygame.font.
                # Its generation invalidates Font objects even when get_init is true.
                probe = getattr(font, "size", None)
                if callable(probe):
                    probe("")
                return font
            except pygame.error:
                self._fonts.clear()
        if not pygame.font.get_init():
            pygame.font.init()
        path = themed or (
            str(BUNDLED_FONT_PATH) if BUNDLED_FONT_PATH.is_file() else None
        )
        font = pygame.font.Font(path, int(size))
        self._fonts[key] = font
        return font
