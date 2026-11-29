# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helper interface used by Agent 07, One out, one in.

A thin layer over ``module03`` (Core 03, "Scale a study"): the study
preparation, the stage settings and the store the refill step takes as
an input. The result helpers live in ``helpers/visualize/agent07.py`` and
are re-exported here as ``visualize_*``. The step contracts live in
``agent07_check``.

Every line the loader and the session block print is in ``LINES`` below.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch

from . import module03 as _m3
from .common import configure_tutorial as _configure_tutorial
from .module03 import show_scheduling_widget, time_route
from .visualize.agent07 import (
    visualize_refill,
    visualize_routes,
    visualize_stage_changes,
    visualize_staged,
)

__all__ = [
    "CudaCompletionSink",
    "configure_tutorial",
    "load_capacity",
    "load_stage_settings",
    "make_work_dir",
    "prepare_ncia_trajectories",
    "show_scheduling_widget",
    "show_session",
    "stage_settings",
    "time_route",
    "visualize_refill",
    "visualize_routes",
    "visualize_stage_changes",
    "visualize_staged",
]

WORK_DIR = Path(__file__).resolve().parents[1] / "agent07_work"
NOTEBOOK = "notebooks/alchemi-agent-07-one-out-one-in.ipynb"
AGENT_GUIDE = Path(__file__).resolve().parents[1] / "AGENT-GUIDE.md"
STUDY_TABLE = Path(__file__).resolve().parents[1] / "data" / "agent07" / "study_complexes.csv"
INITIAL_TEMPERATURE = 50.0  # K for each independent velocity draw
RANDOM_SEED = 42
BATCH_MULTIPLIER = 26  # trajectories per complex (the notebook's value): 3,874 trajectories
# The capacity (the notebook's values), chosen for the course GPU (L40S).
MAX_BATCH_SIZE = 1308  # trajectories in the active batch
MAX_ATOMS = 20000  # atoms in the active batch
# Complexes below this size are left out of the study: for 4 to 7 atoms the temperature of one
# trajectory swings too widely for the NVT rule. One switch; 0 keeps all 205 complexes.
MIN_ATOMS = 10

# The settings of the two stages. The setup cell of the notebook holds the same line;
# `stage_settings()` returns a copy.
#   temperature, tolerance  NVT ends for a trajectory once its mean temperature over the last
#                           `window` MD steps is within `tolerance` K of `temperature` K
#   nvt_steps               the step cap of NVT: a trajectory leaves NVT here when its rule has not passed
#   nve_steps               the fixed length of NVE: every trajectory runs this many NVE steps
#   dt, friction            MD timestep in fs and Langevin friction per fs, for both stages
STAGE_SETTINGS = dict(
    temperature=300.0, tolerance=60.0, window=100, nvt_steps=600, nve_steps=200, dt=1.0, friction=0.01,
)

# Every line the loader and the session block print.
LINES = {
    "loader": (
        "trajectories: {count:,} trajectories, {draws} velocity draws for each of {complexes} molecular "
        "complexes of {smallest} to {largest} atoms; NCIA250 set of the NCI Atlas (Jan Řezáč and "
        "contributors, CC BY 4.0)"
    ),
    "note_velocities": (
        "note for your agent: each trajectory is one AtomicData with velocities already drawn at "
        "{temperature:g} K; do not draw them again"
    ),
    "note_simulation_id": (
        "note for your agent: each trajectory carries its simulation_id; results are matched to "
        "trajectories by it, so keep it through every batch"
    ),
    "capacity": "capacity: max_batch_size {max_batch_size} trajectories, max_atoms {max_atoms} atoms in the active batch",
    "stage_settings": (
        "stage_settings: temperature {temperature} K, tolerance {tolerance} K, window {window} steps, "
        "nvt_steps {nvt_steps}, nve_steps {nve_steps}, dt {dt} fs, friction {friction} 1/fs"
    ),
    "lesson": (
        "notebook    {notebook}\n"
        "helpers     from helpers import agent07 as helpers\n"
        "work in     notebooks/agent07_work/"
    ),
}


def make_work_dir() -> Path:
    """Create and return the folder where the agent writes its files."""

    WORK_DIR.mkdir(exist_ok=True)
    return WORK_DIR


make_work_dir()


def configure_tutorial() -> None:
    """Apply the course plot and display style (light only)."""

    _configure_tutorial()


def show_session() -> None:
    """Show the agent guide once (rendered in a kernel, plain text elsewhere), then the three lines of this lesson."""

    text = AGENT_GUIDE.read_text(encoding="utf-8")
    try:
        from IPython import get_ipython
        from IPython.display import Markdown, display
    except ImportError:
        get_ipython = None
    if get_ipython is not None and get_ipython() is not None:
        display(Markdown(text))  # inside a notebook kernel: the guide once, rendered
    else:
        print(text)  # a script or the step check: the guide as plain text
    print(LINES["lesson"].format(notebook=NOTEBOOK))


def load_capacity() -> tuple[int, int]:
    """Return ``(max_batch_size, max_atoms)``, the capacity of the active batch: (1308, 20000).

    Prints one line: "capacity: max_batch_size 1308 trajectories, max_atoms 20000 atoms in the
    active batch".
    """

    print(LINES["capacity"].format(max_batch_size=MAX_BATCH_SIZE, max_atoms=MAX_ATOMS))
    return MAX_BATCH_SIZE, MAX_ATOMS


def load_stage_settings() -> dict:
    """Return the settings of the two stages, a dict: temperature, tolerance, window, nvt_steps,
    nve_steps, dt, friction.

    Prints one line: "stage_settings: temperature 300.0 K, tolerance 60.0 K, window 100 steps,
    nvt_steps 600, nve_steps 200, dt 1.0 fs, friction 0.01 1/fs".
    """

    settings = dict(STAGE_SETTINGS)
    print(LINES["stage_settings"].format(**settings))
    return settings


def stage_settings() -> dict:
    """Return a copy of the stage settings of the study."""

    return dict(STAGE_SETTINGS)


def prepare_ncia_trajectories(
    device: torch.device | str,
    *,
    batch_multiplier: float = BATCH_MULTIPLIER,
    min_atoms: int | None = None,
):
    """Return ``(trajectories, composed_model)`` for the NCIA250 complexes and print what they are.

    ``trajectories`` is a tuple of ``AtomicData``, one per trajectory (not a ``Batch``).
    ``batch_multiplier`` trajectories per complex. The study keeps the complexes
    of ``min_atoms`` atoms and more (default ``MIN_ATOMS``, 10): 149 of the 205,
    so 26 gives 3,874. A value below 1 keeps the first part of the set (for a quick
    run on a CPU). Velocities are drawn at 50 K with a fixed seed.

    The loader prints one line on the data and the notes for the agent:

    - each trajectory is one AtomicData with velocities already drawn at 50 K; do
      not draw them again
    - each trajectory carries its simulation_id; results are matched to
      trajectories by it, so keep it through every batch
    """

    records, model = _m3.prepare_ncia250_trajectories(
        device,
        batch_multiplier=batch_multiplier,
        initial_temperature=INITIAL_TEMPERATURE,
        random_seed=RANDOM_SEED,
    )
    smallest = MIN_ATOMS if min_atoms is None else int(min_atoms)
    source = _source_complexes()
    kept, complexes = [], set()
    for index, record in enumerate(records):
        if int(record.num_nodes) >= smallest:
            kept.append(record)
            complexes.add(index % source)  # module03 repeats the complexes in the order of the set
    kept = tuple(kept)
    for simulation_id, record in enumerate(kept):
        record.simulation_id = torch.full_like(record.simulation_id, simulation_id)
    sizes = [int(record.num_nodes) for record in kept]
    print(
        LINES["loader"].format(
            count=len(kept),
            draws=len(kept) // max(len(complexes), 1),
            complexes=len(complexes),
            smallest=min(sizes, default=0),
            largest=max(sizes, default=0),
        )
    )
    print(LINES["note_velocities"].format(temperature=INITIAL_TEMPERATURE))
    print(LINES["note_simulation_id"])
    return kept, model


def _source_complexes() -> int:
    """The number of complexes in the NCIA250 set (205), from the table of the default data."""

    return len(pd.read_csv(STUDY_TABLE))


class CudaCompletionSink(_m3.CudaCompletionSink):
    """The course store for finished trajectories; it keeps them on the device of the run.

    Core 03's sink, with two additions: it also works without a GPU, and it
    records the active batch each time trajectories leave it. From that record
    come the number of trajectories that entered after the first batch
    (``admitted_inflight``) and how full the batch was (``occupancy``).
    """

    def __init__(self, capacity: int, device: torch.device | str | None = None) -> None:
        # The device defaults to the GPU when there is one, so the capacity alone makes a store.
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._capacity = int(capacity)
        self._device = torch.device(device)
        self._batches = []
        self._count = 0
        self._first_batch: torch.Tensor | None = None
        self._occupancy: list[tuple[int, int]] = []

    def write(self, batch, mask: torch.Tensor | None = None) -> None:
        if mask is not None:
            # Refill hands over the whole active batch with a mask of the finished ones. Nothing
            # is admitted before the first trajectory leaves, so the first call shows the first batch.
            if self._first_batch is None and hasattr(batch, "simulation_id"):
                self._first_batch = batch.simulation_id.reshape(-1).detach().cpu().clone()
            self._occupancy.append((int(batch.num_graphs), int(batch.num_nodes)))
        super().write(batch, mask)

    def zero(self) -> None:
        super().zero()
        self._first_batch = None
        self._occupancy = []

    @property
    def admitted_inflight(self) -> int | None:
        """Finished trajectories that were not in the first active batch."""

        if self._first_batch is None:
            return None
        ids = torch.cat([b.simulation_id.reshape(-1).cpu() for b in self._batches])
        return int((~torch.isin(ids, self._first_batch)).sum())

    @property
    def occupancy(self) -> list[tuple[int, int]]:
        """(trajectories, atoms) in the active batch at each moment trajectories left it."""

        return list(self._occupancy)


if __name__ == "__main__":
    from .agent07_check import main

    sys.exit(main(sys.argv[1:]))
