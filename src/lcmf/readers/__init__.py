"""Log readers: one protocol, several data sources."""

from __future__ import annotations

import os
from functools import lru_cache

from .base import (
    BoundingBox3D,
    EgoPose,
    Frame,
    Lane,
    LogMap,
    LogReader,
    Polygon,
    SegmentData,
    SensorCalibration,
    SensorFrame,
    make_transform_tree,
)

__all__ = [
    "BoundingBox3D",
    "EgoPose",
    "Frame",
    "Lane",
    "LogMap",
    "LogReader",
    "Polygon",
    "SegmentData",
    "SensorCalibration",
    "SensorFrame",
    "make_transform_tree",
    "SynthLogReader",
    "NuScenesLogReader",
    "open_reader",
]


def open_reader(root: str, cache_segments: bool = True):
    """Open a dataset directory with the reader that fits its layout.

    A nuScenes dataroot has a ``v1.0-*`` metadata directory; anything else is
    treated as a directory of generated segments.
    """
    root = os.path.abspath(root)
    versions = sorted(d for d in os.listdir(root) if d.startswith("v1.0-")) if os.path.isdir(root) else []
    if versions:
        return _nuscenes_reader(root, versions[0], cache_segments)
    from .synth_reader import SynthLogReader

    return SynthLogReader(root, cache_segments=cache_segments)


@lru_cache(maxsize=2)
def _nuscenes_reader(root: str, version: str, cache_segments: bool):
    """One reader per process: loading the metadata tables takes seconds."""
    from .nuscenes_reader import NuScenesLogReader

    return NuScenesLogReader(root, version=version, cache_segments=cache_segments)


def __getattr__(name: str):
    """Lazily expose the concrete readers so importing the package stays cheap."""
    if name == "SynthLogReader":
        from .synth_reader import SynthLogReader

        return SynthLogReader
    if name == "NuScenesLogReader":
        from .nuscenes_reader import NuScenesLogReader

        return NuScenesLogReader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
