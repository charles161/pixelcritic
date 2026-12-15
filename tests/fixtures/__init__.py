# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Reusable test fixtures for PixelCritic suites."""

from .fuzzer_apps import (
    APP_SPECS,
    APP_SPECS_BY_ID,
    AppSpec,
    LocalFuzzerTestbed,
    render_app_html,
)

__all__ = [
    "APP_SPECS",
    "APP_SPECS_BY_ID",
    "AppSpec",
    "LocalFuzzerTestbed",
    "render_app_html",
]
