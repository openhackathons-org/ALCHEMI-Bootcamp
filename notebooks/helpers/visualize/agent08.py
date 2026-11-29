# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Result helpers of Agent 08, Paths of least resistance, batched.

One helper per result, each named ``visualize_<what it shows>``. Each draws
its figure or table and prints one plain line with the numbers, so an agent
that does not run cells can read them from the cell's output. The tables,
figures and log reading they use live in ``helpers.agent08_views``.
"""

from .. import agent08_views as _views

__all__ = [
    "visualize_energy_profiles",
    "visualize_neb_log",
    "visualize_paths",
    "visualize_saddle_table",
    "visualize_vacancy_hop",
]


# ---------------------------------------------------------------------------
# Step 1: the paths
# ---------------------------------------------------------------------------


def _paths_line(paths, reaction_names) -> str:
    """The plain line under the paths view: how many paths, and the images of each."""

    words = _views.LABELS["lines"]
    rows = _views.paths_rows(paths, reaction_names)[1]
    items = "; ".join(words["paths_item"].format(name=name, images=images) for name, images, _ in rows)
    return words["paths"].format(count=len(rows), items=items)


def visualize_paths(paths, reaction_names) -> None:
    """Show every path: a table with one row per path, and its images in a 3D player.

    Takes ``paths``, the one ``Batch`` from ``interpolate_paths`` with one
    group of images per path, and ``reaction_names`` from the loader.

    Prints one line: the number of paths in the batch and the images of each,
    for example ``paths: 4 in one Batch; images per path: ammonia inversion 8; ...``.
    """

    headers, rows = _views.paths_rows(paths, reaction_names)
    _views._display_html(_views._html_table(headers, rows))
    _views._display_html(_views.paths_player_markup(paths, reaction_names))
    print(_paths_line(paths, reaction_names))


# ---------------------------------------------------------------------------
# Step 2: the NEB run
# ---------------------------------------------------------------------------


def _neb_log_line(neb_log, reaction_names) -> str:
    """The plain line under the log view: the first step at which each path was finished."""

    words = _views.LABELS["lines"]
    items = "; ".join(
        words["neb_log_item"].format(name=d["name"], step=d["stop_step"]) for d in _views.neb_log_data(neb_log, reaction_names)
    )
    return words["neb_log"].format(items=items)


def visualize_neb_log(neb_log, reaction_names) -> None:
    """Plot each path's force against the step, and list where each path stopped.

    Takes ``neb_log``, the path of the NEB run's diagnostics CSV, and
    ``reaction_names``. A path stops at the first logged step at which it is
    finished; a path the step budget cut off stops at its last row.

    Prints one line: the stopping step of each path, for example
    ``stopped at step (first step finished): ammonia inversion 75; ...``.
    """

    _views._show(_views.build_neb_log_figure(neb_log, reaction_names), _views.LABELS["neb_log"]["alt"])
    headers, rows = _views.neb_log_rows(neb_log, reaction_names)
    _views._display_html(_views._html_table(headers, rows))
    print(_neb_log_line(neb_log, reaction_names))


def _profiles_line(relaxed_paths, path_energy, reaction_names, barriers, converged) -> str:
    """The plain line under the profiles: each barrier in eV, as ``barriers`` holds it, and in kcal/mol."""

    words = _views.LABELS["lines"]
    items = "; ".join(
        words["profiles_item"].format(
            name=d["name"],
            ev=d["barrier"] / _views.KCAL_PER_EV,
            kcal=d["barrier"],
            flag=_views.LABELS["profiles"]["yes"] if d["converged"] else _views.LABELS["profiles"]["no"],
        )
        for d in _views.profile_data(relaxed_paths, path_energy, reaction_names, barriers, converged)
    )
    return words["profiles"].format(items=items)


def visualize_energy_profiles(relaxed_paths, path_energy, reaction_names, barriers, converged) -> None:
    """Plot the energy along every path, relative to its first image, in kcal/mol, and list the barriers.

    Takes ``relaxed_paths``, the ``Batch`` the NEB returned; ``path_energy``,
    one energy per image in eV, in the order of the batch; ``reaction_names``;
    ``barriers``, one forward barrier per path in eV; ``converged``, one true
    or false per path. Tensors, arrays and lists are taken. The plot and the
    table under it are in kcal/mol; a path that is not converged is marked
    "unexpected".

    Prints one line: each barrier in eV and in kcal/mol and whether the path
    converged, for example
    ``barriers: ammonia inversion 0.2413 eV (5.57 kcal/mol), converged yes; ...``.
    """

    _views._show(
        _views.build_energy_profiles_figure(relaxed_paths, path_energy, reaction_names, barriers, converged),
        _views.LABELS["profiles"]["alt"],
    )
    headers, rows = _views.profile_rows(relaxed_paths, path_energy, reaction_names, barriers, converged)
    _views._display_html(_views._html_table(headers, rows))
    print(_profiles_line(relaxed_paths, path_energy, reaction_names, barriers, converged))


# ---------------------------------------------------------------------------
# Step 3: saddle point or not
# ---------------------------------------------------------------------------


def _saddle_line(saddle_table) -> str:
    """The plain line under the saddle table: per path, the images marked yes and their count of imaginary modes."""

    words = _views.LABELS["lines"]
    frame = _views.saddle_frame(saddle_table)
    column, found = _views.path_column(frame), _views.saddle_answers(frame)
    if column is None or found is None:
        return words["saddle_unread"]
    image = _views.image_column(frame, column)
    count = next((c for c in frame.columns if _views._is_count(frame, c)), None)
    yes = frame[found[1]] if len(found[1]) == len(frame) else frame.iloc[0:0]
    items = []
    for value in dict.fromkeys(frame[column].tolist()):
        block = yes[yes[column] == value]
        if block.empty:
            items.append(words["saddle_none"].format(name=value))
            continue
        images = ", ".join(str(v) for v in (block[image].tolist() if image is not None else block.index.tolist()))
        if count is None:
            items.append(words["saddle_item"].format(name=value, images=images))
        else:
            counts = ", ".join(str(int(v)) for v in block[count].tolist())
            items.append(words["saddle_item_count"].format(name=value, images=images, count=counts))
    return words["saddle"].format(items="; ".join(items))


def visualize_saddle_table(saddle_table) -> None:
    """Show the learner's saddle table grouped by path, the images of each path in order.

    Takes ``saddle_table``, a pandas DataFrame or a list of rows, one row per
    image of ``relaxed_paths``: a column that names the path (the names in
    ``reaction_names``), a column with the image number counted from 0 within
    each path, a yes-or-no column (``saddle``), and the numbers behind the
    answer (largest force, count of imaginary modes). A line under the table
    marks a path with no yes, or more than one, as "unexpected".

    Prints one line: per path, the images marked yes and their count of
    imaginary modes, for example
    ``saddle points (images marked yes): ammonia inversion image 3 (imaginary modes: 1); ...``.
    """

    _views._display_html(_views.saddle_table_html(saddle_table))
    print(_saddle_line(saddle_table))


# ---------------------------------------------------------------------------
# Section 4: a barrier in a material
# ---------------------------------------------------------------------------


def visualize_vacancy_hop(hop_path, hop_barrier) -> None:
    """Plot the energy along the copper vacancy hop and play its images inside the periodic cell.

    Takes ``hop_path``, the one-path ``Batch`` the NEB returned (it keeps
    the cell, the pbc and the energy of each image from the run), and
    ``hop_barrier``, the barrier in eV. The x axis is the path length with
    minimum-image displacements, so an image outside the cell or an end
    across a cell face is measured by the short hop.

    Prints one line: ``vacancy hop in copper: barrier 0.71 eV``.
    """

    _views._show(_views.build_vacancy_hop_figure(hop_path, hop_barrier), _views.LABELS["hop"]["alt"])
    _views._display_html(_views.vacancy_hop_player_markup(hop_path))
    print(_views.LABELS["lines"]["hop"].format(barrier=float(_views._flat(hop_barrier)[0])))
