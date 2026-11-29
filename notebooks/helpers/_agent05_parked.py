# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parked views of agentic notebook 05, kept for a later notebook.

A timestep scan and a proton hop were pieces of "Guest model" that left the lesson. No notebook
cell calls these views and ``helpers.agent05`` does not re-export them; the tests keep them
working. Their loaders (``load_aspirin``, ``load_malonaldehyde``) and checks (``_parked_problems``)
stay in ``helpers/agent05.py``.
"""

import numpy as np

from .visualize.agent05 import _GREEN, _GREY, _LIGHT_GREY, _course_style, _show

__all__ = ["visualize_proton_hop", "visualize_timestep_scan"]


def visualize_timestep_scan(replica_dt, saved_step, total_energy) -> None:
    """Plot the change of total energy in time, one line per timestep.

    replica_dt: (n_replicas,) fs. saved_step: (n_saved,) steps. total_energy: (n_saved,
    n_replicas) eV. Every line is grey, darker for larger timesteps, named at its end; a copy
    whose energy becomes non-finite is drawn to its last finite point and marked. Prints nothing.
    """

    import torch

    dt = torch.as_tensor(replica_dt).detach().cpu().double().flatten().numpy()
    step = torch.as_tensor(saved_step).detach().cpu().double().flatten().numpy()
    energy = torch.as_tensor(total_energy).detach().cpu().double().numpy()
    if energy.shape != (len(step), len(dt)):
        raise ValueError("total_energy must have shape (n_saved, n_replicas)")
    change = (energy - energy[0]) * 1000.0  # meV from each copy's first saved value
    with _course_style() as plt:
        figure, axis = plt.subplots(figsize=(9.2, 4.0))
        order = np.argsort(dt)
        ends = []   # (label, x, y, colour) at each line's last point
        for rank, c in enumerate(order):
            t_fs = step * dt[c]
            ok = np.isfinite(change[:, c])
            last = int(np.where(ok)[0].max()) if ok.any() else 0
            shade = plt.cm.Greys(0.5 + 0.45 * rank / max(len(order) - 1, 1))
            axis.plot(t_fs[: last + 1], change[: last + 1, c], color=shade, linewidth=1.8)
            ends.append((f"{dt[c]:g} fs", t_fs[last], change[last, c], shade))
            if not ok.all():
                axis.scatter([t_fs[last]], [change[last, c]], marker="x", color=shade, zorder=5)
        axis.set_yscale("symlog", linthresh=1.0)
        axis.axhline(0.0, color=_LIGHT_GREY, linewidth=0.8)
        axis.set(xlabel="time [fs]", ylabel="change of total energy [meV]")
        axis.set_xlim(right=axis.get_xlim()[1] * 1.08)
        _label_line_ends(axis, ends)
        _show(
            figure,
            "Change of total energy over time for copies of one molecule, each with its own timestep.",
        )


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
                                 color=colour, va="center", ha="left", fontsize=7.9)
            box = note.get_window_extent(renderer).padded(2)
            hit = any(box.overlaps(other) for other in placed)
            for px in lines:
                if hit:
                    break
                if abs(px[-1][0] - own[0]) < 0.5 and abs(px[-1][1] - own[1]) < 0.5:
                    continue   # the label's own line
                inside = (px[:, 0] >= box.x0) & (px[:, 0] <= box.x1)
                if inside.any():
                    ys = np.interp(np.linspace(box.x0, box.x1, 12), px[:, 0], px[:, 1], left=np.nan, right=np.nan)
                    hit = bool(np.any((ys >= box.y0) & (ys <= box.y1)))
            if not hit:
                break
            note.remove()
        else:
            note = axis.annotate(label, (x, y), xytext=(gap_pt, 0), textcoords="offset points",
                                 color=colour, va="center", ha="left", fontsize=7.9)
        placed.append(note.get_window_extent(renderer))


def visualize_proton_hop(hop_store, hop_distance, cv_grid, free_energy) -> None:
    """Plot the hop distance of each walker over time, beside the free-energy profile.

    hop_distance: (n_saved, n_walkers) in Å. cv_grid: (n_bins,) in Å. free_energy: (n_bins,)
    in eV. hop_store holds the saved frames of one walker (kept for a structure player).
    The walkers are grey; the free-energy profile is green. Prints nothing.
    """

    import torch

    distance = torch.as_tensor(hop_distance).detach().cpu().double().numpy()
    grid = torch.as_tensor(cv_grid).detach().cpu().double().numpy()
    profile = torch.as_tensor(free_energy).detach().cpu().double().numpy()
    with _course_style() as plt:
        figure, (left, right) = plt.subplots(1, 2, figsize=(9.2, 4.0), gridspec_kw={"width_ratios": [1.5, 1]})
        for walker in range(distance.shape[1]):
            left.plot(distance[:, walker], linewidth=1.0, alpha=0.8, color=_GREY if walker == 0 else _LIGHT_GREY)
        left.set(xlabel="time, in saved frames", ylabel="distance, hydrogen to far oxygen [Å]")
        left.set_title("Each walker")
        right.plot(grid, profile, color=_GREEN, linewidth=2.6)
        right.axhline(0.0, color=_LIGHT_GREY, linewidth=0.8)
        right.set(xlabel="distance [Å]", ylabel="free energy [eV]")
        right.set_title("Free-energy profile")
        _show(
            figure,
            "Hop distance of each walker over time, and the free-energy profile along that distance.",
        )
