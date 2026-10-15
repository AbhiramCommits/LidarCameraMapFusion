"""LidarCameraMapFusion (``lcmf``): multimodal LiDAR + camera + 3D-map fusion.

The package turns raw sensor logs into ML-ready, SQL-queryable training records
and automatically flags map-versus-sensor inconsistencies.

Module map
----------
``lcmf.geometry``       pure-NumPy transforms, quaternions, camera model, boxes
``lcmf.synth.generate`` synthetic nuScenes-style log generator (CLI)
``lcmf.readers``        ``LogReader`` protocol + synthetic and nuScenes adapters
``lcmf.preprocess``     voxel downsampling, ego-motion compensation, cropping
``lcmf.fusion``         LiDAR -> camera projection and per-object association
``lcmf.mapping``        map join, lane association, discrepancy detection
``lcmf.records``        versioned Parquet record schema and record builder
``lcmf.pipeline``       parallel batch processing to partitioned Parquet
``lcmf.query``          DuckDB analytical queries and dataset slicing
``lcmf.native``         optional C++ projection kernel with a NumPy fallback
``lcmf.qa``             projection-overlay / BEV / contact-sheet renderers
``lcmf.evaluate``       projection-IoU and discrepancy precision/recall metrics
``lcmf.cli``            ``python -m lcmf.cli`` command line interface
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
