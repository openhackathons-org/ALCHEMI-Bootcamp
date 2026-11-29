# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Result helpers of Agent 03, Ready-made: every function that shows a result is named
``visualize_<what it shows>``, draws one 920 px picture or table and prints one plain line with
the numbers it shows. ``helpers.agent03`` re-exports them, so a notebook calls
``helpers.visualize_<...>(...)``.

Only the ``visualize_*`` functions are public (``__all__``). Each has a private ``_build_*``
partner that returns the Matplotlib figure, and the private ``_*_data`` functions hold the numbers
both use.
"""

from __future__ import annotations

import contextlib
import functools
from pathlib import Path
from typing import Any

import numpy as np

from ..agent03_text import LABELS, MESSAGES, _say  # noqa: F401  (MESSAGES for readers of this module)

__all__ = [
    "visualize_batch_speedup",
    "visualize_crystal_forces",
    "visualize_energy_drift",
    "visualize_relaxed_forces",
    "visualize_speed_table",
    "visualize_start_temperature",
    "visualize_temperature_ladder",
]

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_STYLE = _PROJECT_ROOT / "shared" / "alchemi-figure.mplstyle"
DISPLAY_PX = 920

# Colours of the course figure style: green main result, grey baseline, ink reference.
GREEN, GREY, LIGHT_GREY, INK = "#76B900", "#6F6F6F", "#B8B8B8", "#1A1A1A"
# The force colours of the crystal grid, from small to large forces: neutral grey to red.
GRID_COLORS = ("#E4E4E4", "#F0B49C", "#D1352B")
# The energy-drift axis spans at least this much on each side of zero, in meV per atom, and grows
# when a crystal drifts further, so that numerical noise does not fill the plot.
DRIFT_AXIS_FLOOR_MEV = 1.0


def _array(values: Any) -> np.ndarray:
    """Return a tensor or array-like as a float NumPy array on the host."""

    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    return np.asarray(values, dtype=float)


@contextlib.contextmanager
def _course_style():
    """The course figure style (Open Sans, 920 px wide) for everything drawn inside."""

    import matplotlib.pyplot as plt

    from ..common import register_course_fonts

    register_course_fonts()  # before the style names the course font
    with plt.style.context(str(_STYLE)):
        yield


def _in_course_style(build):
    """Run a ``build_*`` function inside the course figure style."""

    @functools.wraps(build)
    def wrapper(*args, **kwargs):
        with _course_style():
            return build(*args, **kwargs)

    return wrapper


def _new_figure(*args, **kwargs):
    """``plt.subplots``, with Matplotlib imported only when a figure is drawn."""

    import matplotlib.pyplot as plt

    return plt.subplots(*args, **kwargs)


def _show(figure, alt: str) -> None:
    """Show a figure as one picture, at most 920 px wide, with alt text."""

    from base64 import b64encode
    from html import escape
    from io import BytesIO

    import matplotlib.pyplot as plt
    from IPython.display import HTML, display

    buffer = BytesIO()
    with _course_style():
        figure.savefig(buffer, format="png", dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)
    payload = b64encode(buffer.getvalue()).decode("ascii")
    display(
        HTML(
            f'<img src="data:image/png;base64,{payload}" alt="{escape(alt, quote=True)}" '
            f'style="display:block;box-sizing:border-box;width:100%;max-width:{DISPLAY_PX}px;'
            'height:auto;margin:0">'
        )
    )


def _seconds_text(value: float) -> str:
    """A time for a bar label: three figures up to 100 s, whole seconds above."""

    if value >= 100:
        return f"{value:.0f} s"
    return f"{value:.1f} s" if value >= 10 else f"{value:.2f} s"


# ---------------------------------------------------------------------------
# The crystal grid: visualize_crystal_forces
# ---------------------------------------------------------------------------


@_in_course_style
def _build_crystal_grid_figure(crystal_batch, start_max_force):
    """One box per crystal, coloured by its largest force on an atom; red = far from the minimum."""

    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    force = _array(start_max_force).reshape(-1)
    n = force.size
    if hasattr(crystal_batch, "num_graphs") and int(crystal_batch.num_graphs) != n:
        raise ValueError(_say("grid_mismatch", n=n, m=int(crystal_batch.num_graphs)))
    finite = force[np.isfinite(force) & (force > 0)]
    vmin = float(finite.min()) if finite.size else 1.0
    vmax = float(finite.max()) if finite.size else 10.0
    if vmax <= vmin:
        vmax = vmin * 10.0
    cmap = LinearSegmentedColormap.from_list("force", GRID_COLORS).with_extremes(bad="#FFFFFF")
    cols = min(n, 25)
    rows = -(-n // cols)
    values = np.full(rows * cols, np.nan)
    values[:n] = force
    values = np.ma.masked_invalid(values.reshape(rows, cols))
    figure, axis = _new_figure(figsize=(9.2, max(1.8, 0.34 * rows + 1.0)))
    mesh = axis.pcolormesh(
        values, cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax), edgecolors="white", linewidth=2.0
    )
    axis.set_xlim(0, cols)
    axis.set_ylim(rows, 0)
    axis.set_aspect("equal")
    axis.axis("off")
    colorbar = figure.colorbar(mesh, ax=axis, orientation="horizontal", shrink=0.5, aspect=40, pad=0.04)
    colorbar.set_label(LABELS["grid"]["colorbar"])
    colorbar.outline.set_visible(False)
    return figure


def visualize_crystal_forces(crystal_batch, start_max_force) -> None:
    """Show one box per crystal, coloured by its largest force on an atom.

    Takes: crystal_batch (Batch, n_structures graphs); start_max_force (n_structures,) eV/Å, the
    largest force on any atom of each crystal.
    Prints: the smallest, median and largest start_max_force, eV/Å.
    """

    _show(_build_crystal_grid_figure(crystal_batch, start_max_force), LABELS["grid"]["alt"])
    force = _array(start_max_force).reshape(-1)
    print(_say("grid_line", n=force.size, lo=float(np.min(force)), med=float(np.median(force)), hi=float(np.max(force))))


# ---------------------------------------------------------------------------
# Forces before and after the relaxation: visualize_relaxed_forces
# ---------------------------------------------------------------------------


def _log_edges(low: float, threshold: float, high: float, total: int = 30) -> np.ndarray:
    """Log-spaced bin edges with the threshold as one edge, so no bin straddles it."""

    below = np.log10(threshold / low)
    above = np.log10(high / threshold)
    n_below = max(3, round(total * below / (below + above)))
    n_above = max(3, total - n_below)
    return np.unique(
        np.concatenate(
            [np.geomspace(low, threshold, n_below + 1), np.geomspace(threshold, high, n_above + 1)]
        )
    )


def _histogram_data(start_max_force, relaxed_max_force, force_threshold) -> dict[str, Any]:
    """Bin edges and counts of both histograms, and how many relaxed crystals sit above the threshold."""

    start = _array(start_max_force).reshape(-1)
    relaxed = _array(relaxed_max_force).reshape(-1)
    threshold = float(_array(force_threshold).reshape(-1)[0])
    floor = 1e-6
    start = np.clip(start[np.isfinite(start)], floor, None)
    relaxed = np.clip(relaxed[np.isfinite(relaxed)], floor, None)
    both = np.concatenate([start, relaxed])
    low = min(float(both.min()) * 0.8, threshold * 0.5)
    high = max(float(both.max()) * 1.25, threshold * 2.0)
    edges = _log_edges(low, threshold, high)
    return {
        "edges": edges,
        "start": np.histogram(start, bins=edges)[0],
        "relaxed": np.histogram(relaxed, bins=edges)[0],
        "threshold": threshold,
        "relaxed_above": int((relaxed > threshold).sum()),
    }


@_in_course_style
def _build_force_histograms_figure(start_max_force, relaxed_max_force, force_threshold):
    """Two histograms on one log axis: after the relaxation on the left, at the start on the right."""

    data = _histogram_data(start_max_force, relaxed_max_force, force_threshold)
    edges = data["edges"]
    labels = LABELS["histograms"]
    figure, (left, right) = _new_figure(1, 2, figsize=(9.2, 4.0), sharex=True, sharey=True)
    for axis, key, color, xlabel in (
        (left, "relaxed", GREEN, labels["xlabel_relaxed"]),
        (right, "start", GREY, labels["xlabel_start"]),
    ):
        axis.stairs(data[key], edges, fill=True, color=color, alpha=0.9, linewidth=0)
        axis.axvline(data["threshold"], color=INK, linestyle="--", linewidth=1.4, zorder=5)
        axis.set_xscale("log")
        axis.set_xlabel(xlabel)
    left.set_ylabel(labels["ylabel"])
    left.annotate(
        labels["threshold"],
        xy=(data["threshold"], 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(4, -4),
        textcoords="offset points",
        va="top",
        ha="left",
        color=INK,
    )
    left.set_xlim(edges[0], edges[-1])
    return figure


def visualize_relaxed_forces(start_max_force, relaxed_max_force, force_threshold) -> None:
    """Show the largest force of each crystal after the relaxation (left) and at the start (right).

    Takes: start_max_force, relaxed_max_force: (n_structures,) eV/Å, the largest force on any atom
    of each crystal (the length of the force vector); force_threshold: one number, eV/Å.
    Prints: how many crystals end at or below force_threshold, the largest force at the start and
    after the relaxation; then whether every relaxed crystal is below the threshold.
    """

    _show(
        _build_force_histograms_figure(start_max_force, relaxed_max_force, force_threshold),
        LABELS["histograms"]["alt"],
    )
    above = _histogram_data(start_max_force, relaxed_max_force, force_threshold)["relaxed_above"]
    start, relaxed = _array(start_max_force).reshape(-1), _array(relaxed_max_force).reshape(-1)
    threshold = float(_array(force_threshold).reshape(-1)[0])
    print(_say("histograms_line", below=int((relaxed <= threshold).sum()), n=relaxed.size, threshold=threshold,
               start=float(np.max(start)), relaxed=float(np.max(relaxed))))
    print(_say("relaxed_above", k=above) if above else _say("relaxed_all_below"))


# ---------------------------------------------------------------------------
# Batched against one by one: visualize_batch_speedup
# ---------------------------------------------------------------------------


def _speedup_data(batch_seconds, single_seconds, n_structures) -> dict[str, Any]:
    """The batched time, and the one-by-one time projected from the timed structures."""

    singles = _array(single_seconds).reshape(-1)
    batched = float(_array(batch_seconds).reshape(-1)[0])
    return {
        "batched": batched,
        "one_by_one": float(singles.mean()) * int(n_structures),
        "n_timed": int(singles.size),
    }


@_in_course_style
def _build_batch_speedup_figure(batch_seconds, single_seconds, n_structures):
    """Two bars: the batched run and the one-by-one time projected from the timed structures."""

    data = _speedup_data(batch_seconds, single_seconds, n_structures)
    labels = LABELS["speedup"]
    figure, axis = _new_figure(figsize=(9.2, 4.0))
    names = [
        labels["batched"],
        f'{labels["one_by_one"]}\n({labels["projected"].format(n=data["n_timed"])})',
    ]
    values = [data["batched"], data["one_by_one"]]
    bars = axis.bar(names, values, width=0.5, color=[GREEN, GREY])
    top = max(values)
    for bar, value in zip(bars, values):
        axis.annotate(
            _seconds_text(value),
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=INK,
        )
    axis.set_ylim(0, top * 1.15)
    axis.set_ylabel(labels["ylabel"])
    axis.tick_params(axis="x", length=0)
    return figure


def visualize_batch_speedup(batch_seconds, single_seconds, n_structures) -> None:
    """Show the time of the batched run beside the one-by-one time projected from the timed structures.

    Takes:
    batch_seconds: one number, s, the time to relax the whole batch in one run.
    single_seconds: (2,) s, the time to relax two crystals one at a time, each of about the
    average atom count of the batch; the helper projects their mean to n_structures crystals.
    n_structures: the number of crystals in the batch.
    Prints: the batched time, the projected one-by-one time and their ratio.
    """

    _show(
        _build_batch_speedup_figure(batch_seconds, single_seconds, n_structures),
        LABELS["speedup"]["alt"],
    )
    data = _speedup_data(batch_seconds, single_seconds, n_structures)
    print(_say("speedup_line", batched=data["batched"], one=data["one_by_one"], k=data["n_timed"],
               n=int(n_structures), ratio=data["one_by_one"] / data["batched"]))


# ---------------------------------------------------------------------------
# Starting temperatures: visualize_start_temperature
# ---------------------------------------------------------------------------


@_in_course_style
def _build_start_temperature_figure(start_temperature):
    """One dot per crystal: its starting temperature, on an axis that starts at 0 K."""

    temperature = _array(start_temperature).reshape(-1)
    labels = LABELS["temperature"]
    figure, axis = _new_figure(figsize=(9.2, 4.0))
    axis.plot(np.arange(1, temperature.size + 1), temperature, "o", color=GREEN, markersize=3.5)
    top = float(np.nanmax(temperature)) if temperature.size else 1.0
    axis.set_ylim(0, max(top * 1.25, 1.0))
    axis.set_xlim(0, temperature.size + 1)
    axis.set_xlabel(labels["xlabel"])
    axis.set_ylabel(labels["ylabel"])
    return figure


def visualize_start_temperature(start_temperature) -> None:
    """Show the starting temperature of each crystal.

    Takes: start_temperature (n_structures,) K.
    Prints: the mean, standard deviation, smallest and largest start_temperature, K.
    """

    _show(_build_start_temperature_figure(start_temperature), LABELS["temperature"]["alt"])
    t = _array(start_temperature).reshape(-1)
    print(_say("temperature_line", n=t.size, mean=float(t.mean()), std=float(t.std()), lo=float(t.min()), hi=float(t.max())))


# ---------------------------------------------------------------------------
# Energy conservation: visualize_energy_drift
# ---------------------------------------------------------------------------


def _drift_data(time_fs, crystal_energy, md_batch) -> dict[str, np.ndarray]:
    """Change of the total energy per atom since the first saved row, in meV, one column per crystal."""

    time = _array(time_fs).reshape(-1)
    energy = _array(crystal_energy)
    atoms = _array(md_batch.num_nodes_per_graph).reshape(-1)
    if energy.ndim != 2 or energy.shape != (time.size, atoms.size):
        raise ValueError(
            _say("drift_shape", n_saved=time.size, n_structures=atoms.size, found=tuple(energy.shape))
        )
    return {"time": time, "drift": (energy - energy[0]) / atoms * 1000.0}


@_in_course_style
def _build_energy_drift_figure(time_fs, crystal_energy, md_batch):
    """One thin line per crystal: total energy per atom minus its start value."""

    data = _drift_data(time_fs, crystal_energy, md_batch)
    labels = LABELS["drift"]
    figure, axis = _new_figure(figsize=(9.2, 4.0))
    axis.plot(data["time"], data["drift"], color=GREEN, linewidth=0.6, alpha=0.5)
    axis.axhline(0.0, color=INK, linewidth=0.8, zorder=1)
    largest = float(np.nanmax(np.abs(data["drift"]))) if data["drift"].size else 0.0
    half = max(largest * 1.15, DRIFT_AXIS_FLOOR_MEV)
    axis.set_ylim(-half, half)
    axis.set_xlim(float(data["time"].min()), float(data["time"].max()))
    axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    axis.set_xlabel(labels["xlabel"])
    axis.set_ylabel(labels["ylabel"])
    return figure


def visualize_energy_drift(time_fs, crystal_energy, md_batch) -> None:
    """Show the change in total energy per atom of each crystal during the run.

    Takes: time_fs (n_saved,) fs; crystal_energy (n_saved, n_structures) eV, the total energy of
    each crystal; md_batch (Batch), for the atom count of each crystal.
    Prints: over the run, the median and the largest across crystals of each crystal's largest
    change in total energy per atom from the first row, meV/atom.
    """

    _show(_build_energy_drift_figure(time_fs, crystal_energy, md_batch), LABELS["drift"]["alt"])
    data = _drift_data(time_fs, crystal_energy, md_batch)
    largest = np.nanmax(np.abs(data["drift"]), axis=0)  # per crystal, meV/atom
    print(_say("drift_line", length=float(data["time"][-1] - data["time"][0]), med=float(np.median(largest)),
               hi=float(np.max(largest))))


# ---------------------------------------------------------------------------
# Blow-up limits and line labels, shared by the temperature ladder and the step check
# (the parked timestep scan in helpers/_agent03_parked.py uses them too)
# ---------------------------------------------------------------------------


# A copy counts as blown up when its total energy is not finite or leaves its first row by more
# than this (a stable copy moves by meV; the blow-ups seen on crystals were 1e5 eV and more).
SCAN_BLOWUP_EV_PER_ATOM = 1.0
SCAN_BLOWUP_EV_PER_COPY = 10.0  # used where the atom count of the copies is not known (the plot)


def _scan_blowup_rows(change_ev, limit_ev) -> np.ndarray:
    """For each copy, the first saved row whose change of total energy is not finite or larger
    than limit_ev (eV, one number or one per copy); the number of rows when it never is."""

    change = np.asarray(change_ev, dtype=float)
    bad = ~np.isfinite(change) | (np.abs(change) > limit_ev)
    return np.where(bad.any(axis=0), bad.argmax(axis=0), change.shape[0])


def _label_line_ends(axis, ends, gap_pt=4.0, steps_pt=(0, 8, -8, 14, -14, 20, -20)):
    """Name each line at its end, nudged up or down until no other line runs under the name."""

    figure = axis.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    to_px = axis.transData.transform
    lines = [np.column_stack(ln.get_data()) for ln in axis.get_lines() if len(ln.get_xdata()) > 1]
    lines = [to_px(xy[np.isfinite(xy).all(axis=1)]) for xy in lines]
    placed = []
    for label, x, y, colour in ends:
        own = to_px([[x, y]])[0]
        for dy in steps_pt:
            note = axis.annotate(label, (x, y), xytext=(gap_pt, dy), textcoords="offset points",
                                 color=colour, va="center", ha="left")
            box = note.get_window_extent(renderer).padded(2)
            hit = any(box.overlaps(other) for other in placed)
            for px in lines:
                if hit:
                    break
                if abs(px[-1][0] - own[0]) < 0.5 and abs(px[-1][1] - own[1]) < 0.5:
                    continue  # the label's own line
                inside = (px[:, 0] >= box.x0) & (px[:, 0] <= box.x1)
                if inside.any():
                    ys = np.interp(np.linspace(box.x0, box.x1, 12), px[:, 0], px[:, 1], left=np.nan, right=np.nan)
                    hit = bool(np.any((ys >= box.y0) & (ys <= box.y1)))
            if not hit:
                break
            note.remove()
        else:
            note = axis.annotate(label, (x, y), xytext=(gap_pt, 0), textcoords="offset points",
                                 color=colour, va="center", ha="left")
        placed.append(note.get_window_extent(renderer))


def _pool_adjacent(values) -> np.ndarray:
    """The closest non-decreasing sequence to values (least squares, pool adjacent violators)."""

    blocks = []  # [sum, count]
    for value in values:
        blocks.append([float(value), 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            total, count = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
    return np.concatenate([np.full(count, total / count) for total, count in blocks])


def _label_line_ends_apart(axis, ends, gap_pt=4.0, space_pt=1.0, leader_pt=4.0):
    """Name each line at its end value; names that would touch are pushed apart vertically by the
    least needed, in the order of the line ends and inside the axes. A name moved by more than
    leader_pt gets a thin leader to its line end."""

    figure = axis.figure
    notes = [axis.annotate(label, (x, y), xytext=(gap_pt, 0), textcoords="offset points",
                           color=colour, va="center", ha="left") for label, x, y, colour in ends]
    if not notes:
        return
    pt = figure.dpi / 72.0  # pixels per point
    shift = [0.0] * len(notes)
    for _ in range(2):  # a second pass after the layout has settled the axes
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        frame = axis.get_window_extent(renderer)
        boxes = [note.get_window_extent(renderer) for note in notes]
        own = axis.transData.transform([[x, y] for _, x, y, _ in ends])
        step = max(box.height for box in boxes) + space_pt * pt
        # names whose spans overlap left to right share a column and are spaced together
        columns, reach = [], -np.inf
        for i in sorted(range(len(notes)), key=lambda i: boxes[i].x0):
            if not np.isfinite(own[i]).all():
                continue
            if boxes[i].x0 > reach:
                columns.append([])
            columns[-1].append(i)
            reach = max(reach, boxes[i].x1)
        for column in columns:
            column.sort(key=lambda i: (own[i, 1], i))
            stack = step * np.arange(len(column))
            low = _pool_adjacent(own[column, 1] - stack)
            low = np.maximum(np.minimum(low, frame.y1 - step / 2 - stack[-1]), frame.y0 + step / 2)
            for k, i in enumerate(column):
                shift[i] = float(low[k] + stack[k] - own[i, 1]) / pt
                notes[i].xyann = (gap_pt, shift[i])
    for note, (label, x, y, colour), dy in zip(notes, ends, shift):
        if abs(dy) > leader_pt:
            note.remove()
            axis.annotate(label, (x, y), xytext=(gap_pt, dy), textcoords="offset points",
                          color=colour, va="center", ha="left",
                          arrowprops={"arrowstyle": "-", "color": colour, "linewidth": 0.6,
                                      "shrinkA": 1.0, "shrinkB": 0.0, "relpos": (0.0, 0.5)})


# ---------------------------------------------------------------------------
# The temperature ladder: visualize_temperature_ladder
# ---------------------------------------------------------------------------

# The ladder's rules and numbers, in one place.
LADDER = {
    # A copy counts as blown up when its energy per atom is not finite or leaves the first row by
    # more than this, in eV per atom. Intact copies reached 3.5 (copper) and 4.7 (diamond) eV per
    # atom at 100,000 K in a trial run; the blow-ups seen on crystals were 1e5 eV per atom and more.
    "blowup_ev_per_atom": 50.0,
    # The zero of the plot is the first row: the copies start from one relaxed
    # crystal, so the first row is its energy. A copy that falls below it by more than this, or a
    # first row that differs between copies by more than this, gets a note. In meV per atom.
    "start_mev": 1.0,
    # A copy whose energy changes by less than this along the run did not move, in eV per atom.
    "flat_ev_per_atom": 1e-9,
    # "Hotter above cooler" is judged on the mean of the last part of the run; the words in
    # MESSAGES["ladder_order"] say "the last third".
    "tail_fraction": 1.0 / 3.0,
    # A first row whose typical size is above this, in eV, reads as the energy of a whole copy,
    # not per atom (MACE-MPA-0 energies per atom stay well inside it).
    "whole_copy_ev": 20.0,
    # The thermostat's target and replica_temperature agree within this relative tolerance.
    "target_rtol": 1e-3,
    # Kinetic temperatures out of order by more than this many standard deviations of the
    # difference are noted; one copy's instantaneous spread is sqrt(2 / (3 N)) of its temperature.
    "kinetic_sigmas": 3.0,
    # The copies' cells agree within this, in Å.
    "cell_angstrom": 1e-4,
    # Line colours from the coldest to the hottest copy (kit blue, grey, kit red).
    "colors": ("#00A3E0", "#B8B8B8", "#E05252"),
}


def _ladder_data(ladder_time_fs, replica_temperature, replica_energy, n_atoms=None) -> dict[str, Any]:
    """The ladder's arrays, which copies blew up, and the notes the data alone can show.

    ``above``: the energy of each copy above the first row, in meV per atom; the first row is
    the crystal before the first step (the lowest value of the row is taken as the zero).
    ``blown``: for each copy, the first saved row that is not finite or leaves the first row by
    more than LADDER["blowup_ev_per_atom"] (the number of rows when it never does). When the energy
    looks like a whole copy's energy, it is divided by ``n_atoms`` if known; otherwise only
    non-finite rows count as blown up. ``notes``: the size note and the "unexpected" lines.
    """

    time = _array(ladder_time_fs).reshape(-1)
    temps = _array(replica_temperature).reshape(-1)
    energy = _array(replica_energy)
    if energy.ndim != 2 or energy.shape != (time.size, temps.size):
        raise ValueError(
            _say("ladder_shape", n_saved=time.size, n_temperatures=temps.size, found=tuple(energy.shape))
        )
    notes = []
    rows = energy.shape[0]
    out = {"time": time, "temps": temps, "notes": notes}
    first = energy[0][np.isfinite(energy[0])] if rows else np.empty(0)
    if first.size == 0:
        return out | {"above": np.full(energy.shape, np.nan), "blown": np.zeros(temps.size, dtype=int)}
    whole = float(np.median(np.abs(first))) > LADDER["whole_copy_ev"]
    per_atom = energy
    if whole:
        atoms = _say("ladder_whole_copy_atoms", n=int(n_atoms)) if n_atoms else ""
        notes.append(_say("ladder_whole_copy", value=float(np.median(first)), atoms=atoms))
        per_atom = energy / float(n_atoms) if n_atoms else energy
    above = (per_atom - per_atom[0][np.isfinite(per_atom[0])].min()) * 1000.0  # meV per atom
    if whole and not n_atoms:
        blown = np.where((~np.isfinite(energy)).any(axis=0), (~np.isfinite(energy)).argmax(axis=0), rows)
    else:
        blown = _scan_blowup_rows(above / 1000.0, LADDER["blowup_ev_per_atom"])
    out |= {"above": above, "blown": blown}
    survive = np.flatnonzero(blown == rows)
    if survive.size == 0:
        notes.append(_say("ladder_all_blown"))
        return out
    if whole and not n_atoms:
        return out  # the scale is not known, so nothing more is judged
    spread = float(np.ptp(above[0][np.isfinite(above[0])]))
    if spread > LADDER["start_mev"]:
        notes.append(_say("ladder_start_differs", spread=spread))
    else:
        below = int((above[:, survive].min(axis=0) < -LADDER["start_mev"]).sum())
        if below:
            notes.append(_say("ladder_below_start", k=below, n=temps.size))
    if survive.size > 1:
        start = min(int(np.floor(rows * (1.0 - LADDER["tail_fraction"]))), rows - 1)
        mean = above[start:].mean(axis=0)
        ranked = survive[np.argsort(temps[survive], kind="stable")]
        for cold, hot in zip(ranked[:-1], ranked[1:]):
            if temps[hot] > temps[cold] and mean[hot] < mean[cold]:  # equal means (no motion) are not "below"
                notes.append(
                    _say("ladder_order", hot=temps[hot], cold=temps[cold], hot_e=mean[hot], cold_e=mean[cold])
                )
    return out


@_in_course_style
def _build_temperature_ladder_figure(ladder_time_fs, replica_temperature, replica_energy):
    """One line per copy: its energy per atom above the first row against time, coloured from cold
    to hot and named with its temperature at its end; a copy that blew up is drawn to its last
    point under the limit and marked with a cross."""

    from matplotlib.colors import LinearSegmentedColormap

    data = _ladder_data(ladder_time_fs, replica_temperature, replica_energy)
    time, temps, energy, blown = data["time"], data["temps"], data["above"], data["blown"]
    labels = LABELS["temperature_ladder"]
    cmap = LinearSegmentedColormap.from_list("ladder", LADDER["colors"])
    figure, axis = _new_figure(figsize=(9.2, 4.0))
    order = np.argsort(temps, kind="stable")
    ends = []
    for rank, c in enumerate(order):
        last = max(int(blown[c]) - 1, 0)
        colour = cmap(rank / max(len(order) - 1, 1))
        axis.plot(time[: last + 1], energy[: last + 1, c], color=colour, linewidth=1.8)
        ends.append((labels["temperature"].format(t=temps[c]), time[last], energy[last, c], colour))
        if blown[c] < energy.shape[0]:
            axis.scatter([time[last]], [energy[last, c]], marker="x", color=colour, zorder=5)
    axis.set(xlabel=labels["xlabel"], ylabel=labels["ylabel"])
    if time.size > 1:
        axis.set_xlim(float(time[0]), float(time[-1]) + 0.08 * float(time[-1] - time[0]))
    axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    _label_line_ends_apart(axis, ends)
    return figure


def visualize_temperature_ladder(ladder_time_fs, replica_temperature, replica_energy) -> None:
    """Show the potential energy of each copy above the relaxed crystal over time, one line per
    temperature, coloured from cold to hot.

    Prints: each copy's energy per atom above the start at mid-run and at the end, meV/atom (or
    when it blew up); then the "unexpected" notes, if any.
    Takes:
    ladder_time_fs: (n_saved,) fs, the time of each saved row; the first row is time 0, the crystal
    before the first step.
    replica_temperature: (n_temperatures,) K, the temperature each copy is held at.
    replica_energy: (n_saved, n_temperatures) eV per atom, the model's potential energy of each
    copy divided by its number of atoms. The plot shows it above the first row, in meV per atom.
    """

    _show(
        _build_temperature_ladder_figure(ladder_time_fs, replica_temperature, replica_energy),
        LABELS["temperature_ladder"]["alt"],
    )
    data = _ladder_data(ladder_time_fs, replica_temperature, replica_energy)
    time, above, blown = data["time"], data["above"], data["blown"]
    rows, mid = above.shape[0], (above.shape[0] - 1) // 2
    copies = []
    for c in np.argsort(data["temps"], kind="stable"):
        t = float(data["temps"][c])
        if blown[c] < rows:
            copies.append(_say("ladder_copy_blown", t=t, when=float(time[blown[c]])))
        else:
            copies.append(_say("ladder_copy", t=t, mid=float(above[mid, c]), end=float(above[-1, c])))
    print(_say("ladder_line", mid=float(time[mid]), end=float(time[-1]), copies="; ".join(copies)))
    for note in data["notes"]:
        print(note)


# ---------------------------------------------------------------------------
# The speed settings: visualize_speed_table
# ---------------------------------------------------------------------------


def _column(table, *names):
    """The first of ``names`` that is a column of ``table``, matched without regard to case."""

    lookup = {str(c).lower(): c for c in table.columns}
    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None


# The speed_settings contract, in one place. speed_table: a pandas DataFrame, one row per case;
# the flag columns hold True or False, the time columns seconds (finite, above 0). setting_roles:
# a dict with a non-empty text for each role key. Column and key names match without regard to case.
SPEED_FLAGS = ("cueq", "compile")
SPEED_TIMES = ("first_call_s", "repeat_s")
SPEED_ROLES = ("cueq", "compile")
# The four cases as (cueq, compile): neither, cuEquivariance only, compile only, both.
SPEED_CASES = ((False, False), (True, False), (False, True), (True, True))


def _flag_value(value):
    """True or False for a bool-like table cell (bool, numpy bool, 0 or 1); None otherwise."""

    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(value)
    return None


def _speed_case_words(case) -> str:
    cueq, comp = case
    return _say("speed_case", cueq=_say("on" if cueq else "off"), compile=_say("on" if comp else "off"))


def _speed_notes(speed_table) -> list[str]:
    """The "unexpected" notes the data alone can show: "both" repeats slower than "neither".

    Silent when the table does not hold those two cases with usable times.
    """

    try:
        cueq, comp, rep = (_column(speed_table, c) for c in ("cueq", "compile", "repeat_s"))
        if cueq is None or comp is None or rep is None:
            return []
        times = {}
        for _, row in speed_table.iterrows():
            case = (_flag_value(row[cueq]), _flag_value(row[comp]))
            times.setdefault(case, float(row[rep]))
        both, neither = times.get((True, True)), times.get((False, False))
    except Exception:
        return []
    if both is None or neither is None or not (np.isfinite(both) and np.isfinite(neither)):
        return []
    return [_say("speed_slower", both=both, neither=neither)] if both > neither else []


def _speed_table_rows(speed_table) -> tuple[list[str], list[list[str]]]:
    """Headers and text rows of the speed table: the four cases, their first-call and repeat times."""

    labels = LABELS["speed_table"]
    columns = [_column(speed_table, c) for c in SPEED_FLAGS + SPEED_TIMES]
    missing = [c for c, found in zip(SPEED_FLAGS + SPEED_TIMES, columns) if found is None]
    if missing:
        raise ValueError(_say("speed_view_columns", missing=", ".join(missing)))
    cueq, comp, first, repeat = columns
    headers = [labels["cueq"], labels["compile"], labels["first_call_s"], labels["repeat_s"]]

    def flag(value) -> str:
        return labels["on"] if bool(value) else labels["off"]

    def seconds(value) -> str:
        value = float(value)
        return "" if value != value else f"{value:.3g}"  # an empty cell for a time that is not a number

    rows = [
        [flag(row[cueq]), flag(row[comp]), seconds(row[first]), seconds(row[repeat])]
        for _, row in speed_table.iterrows()
    ]
    return headers, rows


def _role_rows(setting_roles) -> list[list[str]]:
    names = {"cueq": LABELS["speed_table"]["cueq"], "compile": LABELS["speed_table"]["compile"]}
    roles = {str(k).lower(): v for k, v in dict(setting_roles).items()}
    return [[names[key], str(roles[key])] for key in SPEED_ROLES if key in roles]


def _speed_table_html(speed_table, setting_roles) -> str:
    """The speed table and the role of each setting, as two small HTML tables."""

    from html import escape

    def table(headers, rows, numeric=()):
        head = "".join(f"<th style='text-align:left'>{escape(h)}</th>" for h in headers)
        body = "".join(
            "<tr>"
            + "".join(
                f"<td style='text-align:{'right' if i in numeric else 'left'}'>{escape(c)}</td>"
                for i, c in enumerate(row)
            )
            + "</tr>"
            for row in rows
        )
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    headers, rows = _speed_table_rows(speed_table)
    labels = LABELS["speed_table"]
    return table(headers, rows, numeric=range(2, len(headers))) + table(
        [labels["setting"], labels["role"]], _role_rows(setting_roles)
    )


def visualize_speed_table(speed_table, setting_roles) -> None:
    """Show the first-call and repeat time of each of the four cases and the role of each setting.

    Prints: the first-call and repeat time of each case, s; then the "unexpected" notes, if any.
    Takes:
    speed_table: a pandas DataFrame with one row for each of the four cases and the columns
    ``cueq`` and ``compile`` (True or False: the setting is on or off), ``first_call_s`` (seconds,
    the first call of a freshly loaded model) and ``repeat_s`` (seconds, a repeat of the same call).
    setting_roles: a dict with the keys ``cueq`` and ``compile``; each value is one or two
    sentences on what the setting is for.
    """

    from IPython.display import HTML, display

    display(HTML(_speed_table_html(speed_table, setting_roles)))
    cases = []
    for _, row in speed_table.iterrows():
        case = _speed_case_words((_flag_value(row["cueq"]), _flag_value(row["compile"])))
        cases.append(_say("speed_line_case", case=case, first=float(row["first_call_s"]), repeat=float(row["repeat_s"])))
    print(_say("speed_line", cases="; ".join(cases)))
    for note in _speed_notes(speed_table):
        print(note)
