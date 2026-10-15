"""Shared pytest fixtures.

``tiny_dataset`` is a session-scoped, 3-segment x 4-frame synthetic dataset
generated once into a temporary directory.  It is deliberately tiny (a couple of
hundred thousand points) so the whole suite stays fast on CI, while still
exercising the real generator, the real reader and the real Parquet writer.
"""

from __future__ import annotations

import os

import pytest

SEGMENTS = 3
FRAMES_PER_SEGMENT = 4
SEED = 1234


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Path to a generated ``data/raw``-style tree with 3 segments x 4 frames."""
    from lcmf.synth.generate import GenConfig, generate_segment

    root = tmp_path_factory.mktemp("lcmf_tiny_raw")
    cfg = GenConfig(
        out_dir=str(root),
        segments=SEGMENTS,
        frames_per_segment=FRAMES_PER_SEGMENT,
        seed=SEED,
        beams=16,
        azimuth_steps=180,
        inject_prob=1.0,
    )
    for i in range(SEGMENTS):
        generate_segment(cfg, i)
    return str(root)


@pytest.fixture(scope="session")
def tiny_reader(tiny_dataset: str):
    """A :class:`SynthLogReader` over :func:`tiny_dataset`."""
    from lcmf.readers.synth_reader import SynthLogReader

    return SynthLogReader(tiny_dataset)


@pytest.fixture(scope="session")
def tiny_segment(tiny_reader):
    """The first segment of the tiny dataset."""
    return tiny_reader.read_segment(tiny_reader.list_segments()[0])


@pytest.fixture()
def repo_root() -> str:
    """Absolute path of the repository root (the directory holding ``pyproject.toml``)."""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(here)
