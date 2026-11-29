# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parked code of Agent 03, Ready-made: the timestep scan, a draft exercise with no cells in the
notebook. Its view lives here, outside ``helpers/visualize/``, so an agent that lists the result
helpers finds only those of steps the notebook has. The step contract and check of the scan stay in
``agent03_check`` (``timestep_scan``)."""

from __future__ import annotations

import numpy as np

from .agent03_text import LABELS, _say
from .visualize.agent03 import (
    LIGHT_GREY,
    SCAN_BLOWUP_EV_PER_COPY,
    _array,
    _in_course_style,
    _label_line_ends,
    _new_figure,
    _scan_blowup_rows,
    _show,
)


def _timestep_scan_data(replica_dt, saved_step, total_energy) -> dict[str, np.ndarray]:
    """Time of each saved row for each copy (step x that copy's dt, fs) and the change of total energy.

    The change is the total energy of each copy minus its first saved value, in meV for the whole
    copy (not per atom).
    """

    dt = _array(replica_dt).reshape(-1)
    step = _array(saved_step).reshape(-1)
    energy = _array(total_energy)
    if energy.shape != (step.size, dt.size):
        raise ValueError(
            _say("scan_shape", n_saved=step.size, n_replicas=dt.size, found=tuple(energy.shape))
        )
    return {"dt": dt, "time": step[:, None] * dt[None, :], "change": (energy - energy[0]) * 1000.0}


@_in_course_style
def _build_timestep_scan_figure(replica_dt, saved_step, total_energy):
    """One grey line per timestep (darker for larger), named at its end; a copy that blows up
    (its total energy turns non-finite or leaves its first row by more than SCAN_BLOWUP_EV_PER_COPY)
    is drawn to its last point under that limit and marked with a cross."""

    import matplotlib.pyplot as plt

    data = _timestep_scan_data(replica_dt, saved_step, total_energy)
    dt, time, change = data["dt"], data["time"], data["change"]
    labels = LABELS["timestep_scan"]
    figure, axis = _new_figure(figsize=(9.2, 4.0))
    order = np.argsort(dt)
    blown = _scan_blowup_rows(change / 1000.0, SCAN_BLOWUP_EV_PER_COPY)  # first blown-up row of each copy
    ends = []  # (label, x, y, colour) at each line's last point under the limit
    for rank, c in enumerate(order):
        last = max(int(blown[c]) - 1, 0)
        shade = plt.cm.Greys(0.5 + 0.45 * rank / max(len(order) - 1, 1))
        axis.plot(time[: last + 1, c], change[: last + 1, c], color=shade, linewidth=1.8)
        ends.append((labels["timestep"].format(dt=dt[c]), time[last, c], change[last, c], shade))
        if blown[c] < change.shape[0]:
            axis.scatter([time[last, c]], [change[last, c]], marker="x", color=shade, zorder=5)
    axis.set_yscale("symlog", linthresh=1.0)
    axis.axhline(0.0, color=LIGHT_GREY, linewidth=0.8)
    axis.set(xlabel=labels["xlabel"], ylabel=labels["ylabel"])
    axis.set_xlim(right=axis.get_xlim()[1] * 1.08)
    _label_line_ends(axis, ends)
    return figure


def visualize_timestep_scan(replica_dt, saved_step, total_energy) -> None:
    """Show the change of total energy over time, one line per timestep.

    Takes: replica_dt (n_replicas,) fs; saved_step (n_saved,) steps; total_energy
    (n_saved, n_replicas) eV.
    Prints: nothing (a draft exercise with no cells in the notebook).
    """

    _show(_build_timestep_scan_figure(replica_dt, saved_step, total_energy), LABELS["timestep_scan"]["alt"])
