# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Runtime utilities for PixelCritic screenshot annotation and pixel diffing."""

from pixelcritic.runtime.annotate import (
    SEVERITY_COLORS,
    annotate_image,
    compute_bbox_mae,
)

__all__ = [
    "SEVERITY_COLORS",
    "annotate_image",
    "compute_bbox_mae",
]
