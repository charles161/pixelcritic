# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Playwright browser pool and deterministic verification oracle primitives."""

from pixelcritic.oracle.browser_pool import (
    VIEWPORT_SPECS,
    BrowserPool,
    CaptureResult,
    capture_viewport,
    load_html,
    resize_for_model,
)

__all__ = [
    "VIEWPORT_SPECS",
    "BrowserPool",
    "CaptureResult",
    "capture_viewport",
    "load_html",
    "resize_for_model",
]
