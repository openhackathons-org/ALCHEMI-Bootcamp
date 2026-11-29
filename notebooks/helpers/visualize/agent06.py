# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Result helpers of Agent 06, Hooked in at every step.

Each helper shows one result of a step, drawn to the course standard, and
prints one plain line with its numbers where the result has numbers. The
figures, tables and players are built in ``helpers.agent06_views``.

| Step | Helper |
| --- | --- |
| interaction | ``visualize_interaction_energy``, ``visualize_frames_and_log`` |
| separation_hook | ``visualize_separation`` |
| freeze | ``visualize_displacement`` |
| retire | ``visualize_retired`` |
"""

from __future__ import annotations

from .. import agent06_views as views

__all__ = [
    "visualize_displacement",
    "visualize_frames_and_log",
    "visualize_interaction_energy",
    "visualize_retired",
    "visualize_separation",
]


def _say(line: str) -> None:
    """Print the line under a result as plain text, once, for the learner and for an agent that reads the stream output."""

    print(line)


def visualize_frames_and_log(plain_store, plain_log) -> None:
    """Play the saved frames of the plain run and show its log as a table.

    Takes ``plain_store``, the three complexes at every saved step, and
    ``plain_log``, the log as a DataFrame or as the path of the CSV file (one
    row per complex at each logged step). The table holds the energy and
    temperature of each complex at each logged step. Prints how many records
    the log holds, at how many logged steps, its first and last step, and how
    many saved frames of each complex the player shows.
    """

    from IPython.display import HTML, display

    views._show_player(plain_store)
    table = views.log_table(plain_log)
    display(HTML(table.to_html(index=False, max_rows=12, border=0)))
    _say(views.log_line(table, plain_store))


def visualize_interaction_energy(saved_step, interaction_energy, start_interaction_energy) -> None:
    """Plot the interaction energy of each complex against the MD step, one panel per complex.

    Takes ``saved_step`` (saved steps,), ``interaction_energy`` (saved steps,
    complexes) and ``start_interaction_energy`` (complexes,), the value at the
    starting structure, drawn as a dashed line; any of kcal/mol, eV, kJ/mol or
    Hartree, and the axis names the unit. Prints the mean of each complex along
    the run and its value at the starting structure.
    """

    data = views.interaction_data(saved_step, interaction_energy, start_interaction_energy)
    views._show(views._interaction_figure(data), views.LABELS["interaction"]["alt"])
    _say(views.interaction_line(data))


def visualize_separation(saved_step, interaction_energy, separation, nearest_contact=None) -> None:
    """Plot the interaction energy and both fragment distances of each complex against the MD step.

    Takes ``saved_step`` (saved steps,) and ``interaction_energy``,
    ``separation`` and ``nearest_contact`` (saved steps, complexes), the
    distances in Å. One column per complex: the interaction energy above, the
    two distances below. Called with
    three arguments, ``visualize_separation(saved_step, separation,
    nearest_contact)``, it draws the two distances alone. Prints the largest
    separation and the largest nearest contact of each complex.
    """

    if nearest_contact is None:  # the three-argument form: no interaction energy
        interaction_energy, separation, nearest_contact = None, interaction_energy, separation
    data = views.separation_data(saved_step, separation, nearest_contact, interaction_energy)
    alt = views.LABELS["separation"]["alt" if interaction_energy is None else "alt_energy"]
    views._show(views._separation_figure(data), alt)
    _say(views.separation_line(data))


def visualize_displacement(plain_store, frozen_store, frozen_mask) -> None:
    """Plot how far each atom moved from the first saved frame, plain run beside frozen run.

    Takes ``plain_store`` and ``frozen_store``, the three complexes at every
    saved step of each run, and ``frozen_mask``, boolean with one entry per
    atom of the batch, True for a frozen atom. Prints, for the frozen run, the
    largest distance of a frozen atom and of a free atom from the first saved
    frame, and how many atoms are frozen.
    """

    from IPython.display import Markdown, display

    data = views.displacement_data(plain_store, frozen_store, frozen_mask)
    if data["same_frames"]:
        display(Markdown(views.LABELS["same_frames"]))
        return
    views._show(views._displacement_figure(data), views.LABELS["displacement"]["alt"])
    _say(views.displacement_line(data))


def visualize_retired(stop_step, final_status, retire_store) -> None:
    """Show which complex was retired and when, and play the saved frames.

    Takes ``stop_step``, one MD step per complex and ``-1`` for a complex that
    ran to the end, ``final_status``, the status of each complex after the run,
    and ``retire_store``, the three complexes at every saved step. Prints which
    complex was retired and at which step; the line starts with "Unexpected"
    when the number of retired complexes is not one. Each panel of the player
    shows the nearest contact of its complex at the frame on screen; a retired
    complex also shows its step of retirement and turns grey from then on.
    """

    from IPython.display import HTML, display

    labels = views.LABELS["retired"]
    display(HTML(views._html_table([labels["complex"], labels["step"]], views.retired_rows(stop_step, final_status))))
    _say(views.retired_line(stop_step))
    views._show_player(retire_store, stop_step)
