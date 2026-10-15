"""Log readers: one protocol, several data sources."""

from __future__ import annotations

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
]


def __getattr__(name: str):
    """Lazily expose the concrete readers so importing the package stays cheap."""
    if name == "SynthLogReader":
        from .synth_reader import SynthLogReader

        return SynthLogReader
    if name == "NuScenesLogReader":
        from .nuscenes_reader import NuScenesLogReader

        return NuScenesLogReader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
