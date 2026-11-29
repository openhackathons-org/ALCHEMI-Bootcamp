# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Result views of Agent 08, Paths of least resistance, batched.

Every plot has two layers: a ``build_*`` function that returns a Matplotlib
figure (used by the tests) and a ``visualize_*`` function in
``helpers.visualize.agent08`` that shows it as one 920 px picture. Tables are
shown as tables. ``show_reactions`` shows the loaded data, not a result. The 3D views use the course
viewer (``shared/alchemi-viewer``), light only.

The views accept what a learner's agent returns: tensors or arrays, energies
of shape (n,) or (n, 1), a ``Path`` or a string for the log, a DataFrame or a
list of rows for the table.
"""

from __future__ import annotations

import contextlib
import csv
import functools
import re
import textwrap
from html import escape
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "show_reactions",
]

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_STYLE = _PROJECT_ROOT / "shared" / "alchemi-figure.mplstyle"
DISPLAY_PX = 920
KCAL_PER_EV = 23.0605  # kcal/mol in one eV
GREEN, GREY = "#76B900", "#6F6F6F"

# ---------------------------------------------------------------------------
# Wording on the views: plain labels "Quantity [unit]".
# ---------------------------------------------------------------------------
LABELS = {
    "reactions": {"reactant": "reactant", "product": "product", "title": "The two ends of each reaction"},
    "paths": {
        "path": "Path",
        "images": "Images",
        "atoms": "Atoms",
        "image": "Image",
        "title": "The images of every path",
    },
    "neb_log": {
        "path": "Path",
        "step": "Stopped at step",
        "force": "Force there [eV/Å]",
        "xlabel": "Step",
        "ylabel": "Force [eV/Å]",
        "alt": "The force of each path against the step, one panel for each path. A dot marks the step at which the path stopped.",
    },
    "profiles": {
        "xlabel": "Image",
        "ylabel": "Energy [kcal/mol]",
        "barrier": "{barrier:.2f} kcal/mol",
        "converged": "converged",
        "not_converged": "not converged",
        "alt": "The energy of each image along each path, relative to the reactant, in kcal/mol, one panel for each path.",
        # the table under the plot: one row per path
        "path": "Path",
        "barrier_column": "Barrier [kcal/mol]",
        "converged_column": "Converged",
        "yes": "yes",
        "no": "no",
        "note_column": "",
        "unexpected": "unexpected: the path ran out of steps, so this barrier is an estimate",
    },
    "saddle": {
        # headers of the columns the view recognises; any other column gets its own name, made readable
        "verdict": "Saddle point",
        "image": "Image",
        "count": "Imaginary modes",
        "force": "Largest force",
        "energy": "Energy",
        # the energy column is shown relative to image 0 of its path (the reactant end), in kcal/mol
        "relative_energy": "Relative energy [kcal/mol]",
        "relative_number": "{value:.2f}",
        "frequency": "frequency",
        "eigenvalue": "eigenvalue",
        "number": "{value:.4f}",  # one format for every number that is not a whole number
        "no_path": "saddle_table has no column that names the path of each row, so the rows are shown in one list.",
        "no_image": "saddle_table has no column with the image number of each row.",
        "none": "unexpected: no image of {path} is a saddle point in this table",
        "several": "unexpected: {count} images of {path} are saddle points in this table",
    },
    "hop": {
        "xlabel": "Path length [Å]",
        "ylabel": "Energy [eV]",
        "title": "Vacancy hop in copper: barrier {barrier:.2f} eV",
        "alt": "The energy of each image of the copper vacancy hop, relative to the first image, in eV, "
        "against the minimum-image path length in Å. The highest image is marked.",
        "name": "copper vacancy hop",
        "player_title": "The images of the copper vacancy hop",
        "initial": "initial",
        "final": "final",
    },
    # One plain line under each view with the quantities its analysis task asks for, so that an agent
    # that does not run cells reads them from the cell's output.
    "lines": {
        "paths": "paths: {count} in one Batch; images per path: {items}",
        "paths_item": "{name} {images}",
        "neb_log": "stopped at step (first step finished): {items}",
        "neb_log_item": "{name} {step}",
        "profiles": "barriers: {items}",
        "profiles_item": "{name} {ev:.4f} eV ({kcal:.2f} kcal/mol), converged {flag}",
        "saddle": "saddle points (images marked yes): {items}",
        "saddle_item": "{name} image {images}",
        "saddle_item_count": "{name} image {images} (imaginary modes: {count})",
        "saddle_none": "{name} none",
        "saddle_unread": "saddle_table has no path or no yes-or-no column, so no saddle point is listed",
        "hop": "vacancy hop in copper: barrier {barrier:.2f} eV",
    },
}


def _array(values: Any) -> np.ndarray:
    """Return a tensor or array-like as a NumPy array on the host."""

    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    return np.asarray(values)


def _flat(values: Any) -> np.ndarray:
    """A float vector from a tensor, an array or a list of 0-d tensors."""

    if isinstance(values, (list, tuple)):
        values = [float(_array(v).reshape(-1)[0]) for v in values]
    return _array(values).astype(float).reshape(-1)


def images_per_path(batch) -> list[int]:
    """Number of images in each path of a batch built by ``interpolate_paths``."""

    layout = getattr(batch, "group_layout", None)
    if layout is None:
        raise ValueError(
            "this batch has no groups; a batch of paths comes from interpolate_paths, "
            "one group of images per path"
        )
    return [int(n) for n in layout.num_graphs_per_group.tolist()]


def path_images(batch) -> list[list]:
    """The images of every path as ASE ``Atoms``: one list per path."""

    from ase import Atoms

    counts = [int(n) for n in batch.num_nodes_per_graph.tolist()]
    numbers = _array(batch.atomic_numbers).reshape(-1)
    positions = _array(batch.positions).astype(float).reshape(-1, 3)
    images, start = [], 0
    for count in counts:
        images.append(Atoms(numbers=numbers[start : start + count], positions=positions[start : start + count]))
        start += count
    out, first = [], 0
    for n in images_per_path(batch):
        out.append(images[first : first + n])
        first += n
    return out


def _names(reaction_names, count: int) -> list[str]:
    names = [str(name) for name in reaction_names]
    if len(names) != count:
        raise ValueError(f"reaction_names has {len(names)} names; there are {count} paths")
    return names


# ---------------------------------------------------------------------------
# Tables and pictures
# ---------------------------------------------------------------------------


def _html_table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "".join(f"<th style='text-align:left'>{escape(str(h))}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td style='text-align:left'>{escape(str(c))}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _display_html(markup: str) -> None:
    import warnings

    from IPython.display import HTML, display

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # IPython suggests IFrame for a srcdoc iframe
        display(HTML(markup))


@contextlib.contextmanager
def _course_style():
    """The course figure style (Open Sans, 920 px wide) for everything drawn inside."""

    import matplotlib.pyplot as plt

    from .common import register_course_fonts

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


def _show(figure, alt: str) -> None:
    """Show a figure as one picture, at most 920 px wide, with alt text."""

    from base64 import b64encode
    from io import BytesIO

    import matplotlib.pyplot as plt

    buffer = BytesIO()
    with _course_style():
        figure.savefig(buffer, format="png", dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)
    payload = b64encode(buffer.getvalue()).decode("ascii")
    _display_html(
        f'<img src="data:image/png;base64,{payload}" alt="{escape(alt, quote=True)}" '
        f'style="display:block;box-sizing:border-box;width:100%;max-width:{DISPLAY_PX}px;'
        'height:auto;margin:0">'
    )


def _panels(count: int, height: float = 2.9, max_columns: int = 3):
    """``count`` panels across the 920 px figure, at most ``max_columns`` per row; ``height`` is per row.

    At 17 px a wrapped reaction name needs about a third of the width, a barrier line about half.
    """

    import matplotlib.pyplot as plt

    columns = min(count, max_columns)
    rows = -(-count // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(9.2, height * rows), squeeze=False)
    axes = list(axes.flat)
    for spare in axes[count:]:
        spare.remove()  # one axes per panel
    return figure, axes[:count]


def _title(name: str, extra: str = "") -> str:
    """A panel title that fits a quarter of the figure: the name wrapped, then one more line."""

    lines = textwrap.wrap(name, 22) or [name]
    return "\n".join(lines + ([extra] if extra else []))


# ---------------------------------------------------------------------------
# 3D views (course viewer)
# ---------------------------------------------------------------------------

_VIEW_CSS = (
    ".a08-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}"
    "@media (max-width:640px){.a08-grid{grid-template-columns:minmax(0,1fr)}}"
    ".a08-pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}"
    ".a08-end .av-muted{display:block;margin:4px 2px 0}"
)


def _structure_json(name: str, atoms, positions: np.ndarray) -> dict[str, Any]:
    return {
        "name": name,
        "formula": atoms.get_chemical_formula(),
        "atom_count": len(atoms),
        "symbols": atoms.get_chemical_symbols(),
        "positions": np.round(positions, 4).tolist(),
        "periodic": False,
        "cell": None,
        "cell_edges": [],
    }


def _view_frame(reference: np.ndarray):
    """A turn that faces a structure to the camera; the same turn serves both ends of a path."""

    from .viewers import _to_view_frame, _viewing_rotation

    origin = reference.mean(axis=0)
    rotation = _viewing_rotation(reference)
    return lambda points: _to_view_frame(np.asarray(points, dtype=float), origin, rotation)


# A bowl that flips (corannulene) is shown side-on. The viewer faces the two broadest axes of a molecule to
# the camera, which shows a bowl from above, so its flip is hidden. A path whose ends differ mostly along
# their thinnest axis, in a molecule of at least SIDE_ON_ATOMS atoms, is turned here instead: the thinnest
# axis (the bowl axis) points up the screen and one in-plane axis across it. The view then keeps this turn
# (the viewer's lab frame, as for crystals). Ammonia's umbrella flip moves along its thinnest axis too; the
# atom count keeps it, and every other molecule, on the viewer's own turn.
SIDE_ON_ATOMS = 12
SIDE_ON_SHARE = 0.8  # share of the squared motion between the ends that lies along the thinnest axis
SIDE_ON_LEAN = 12.0  # degrees
_LAB_BOX = 60.0  # Å; the player takes the lab frame from a cell, so a side-on path sits in the middle of this box


def _side_on_turn(first: np.ndarray, last: np.ndarray):
    """The turn that shows a flipping bowl side-on, for both ends and every image; None for any other path.

    Returns a function from positions (n, 3) to turned positions, centred on the two ends. Lab frame of the
    viewer: x to the right, z up the screen, -y toward the camera. The reactant bowl opens upward.
    """

    first, last = np.asarray(first, dtype=float), np.asarray(last, dtype=float)
    if len(first) < SIDE_ON_ATOMS:
        return None
    both = np.vstack([first, last])
    centre = both.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov((both - centre).T))  # eigenvalues ascending: axes[:, 0] is the thinnest
    motion = last - first
    total = float((motion**2).sum())
    if total == 0.0 or float(((motion @ axes[:, 0]) ** 2).sum()) / total < SIDE_ON_SHARE:
        return None
    up = axes[:, 0]
    # the reactant opens upward: atoms far from the axis (the rim) sit higher than atoms near it (the hub)
    rel = first - centre
    height = rel @ up
    radial = np.linalg.norm(rel - np.outer(height, up), axis=1)
    if np.corrcoef(radial, height)[0, 1] < 0:
        up = -up
    # across the screen: the direction of the first atom in the plane, so the turn does not depend on the solver
    across = rel[0] - (rel[0] @ up) * up
    across = across / np.linalg.norm(across) if np.linalg.norm(across) > 1e-6 else axes[:, 2]
    depth = np.cross(up, across)  # x cross y = z, so (across, depth, up) is right-handed
    rotation = np.vstack([across, depth, up])
    # The viewer's camera looks about 23° down; lean the bowl axis back by SIDE_ON_LEAN so the bowl shows
    # nearly edge-on, its curve in profile, with a little of its inside still in view.
    c, s = np.cos(np.radians(SIDE_ON_LEAN)), np.sin(np.radians(SIDE_ON_LEAN))
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]]) @ rotation
    return lambda points: (np.asarray(points, dtype=float) - centre) @ rotation.T


def _iframe(body: str, mount: str, *, title: str, height: int) -> str:
    from . import viewers_three as three

    document = three._viewer_document(
        f"<style>{_VIEW_CSS}</style><div id='root'>{body}</div>",
        mount + three._THEME_TO_BODY + three._AUTO_HEIGHT,
    )
    return (
        f'<iframe title="{escape(title, quote=True)}" srcdoc="{escape(document, quote=True)}" '
        f'style="display:block;width:100%;max-width:{DISPLAY_PX}px;height:{height}px;border:0;'
        'background:transparent;" loading="eager"></iframe>'
    )


def reactions_markup(reactants, products, reaction_names) -> str:
    """The iframe that shows the reactant and the product of each reaction side by side."""

    from .viewers import _json_for_script

    names = _names(reaction_names, len(reactants))
    if len(products) != len(reactants):
        raise ValueError(f"{len(reactants)} reactants and {len(products)} products; one of each per reaction")
    words = LABELS["reactions"]
    cards, mounts = [], []
    for k, (name, a, b) in enumerate(zip(names, reactants, products)):
        side_on = _side_on_turn(a.positions, b.positions)
        turn = side_on or _view_frame(a.positions)
        cards.append(
            f"<div class='av-card a08-card'><div class='av-head'><strong>{escape(name)}</strong></div><div class='a08-pair'>"
            f"<div class='a08-end'><div id='r{k}'></div><span class='av-muted'>{escape(words['reactant'])}</span></div>"
            f"<div class='a08-end'><div id='p{k}'></div><span class='av-muted'>{escape(words['product'])}</span></div>"
            "</div></div>"
        )
        ends = [np.round(turn(atoms.positions), 4) for atoms in (a, b)]
        both = [end.tolist() for end in ends]  # one turn for both ends of a reaction
        for slot, atoms, word, shown in ((f"r{k}", a, words["reactant"], ends[0]), (f"p{k}", b, words["product"], ends[1])):
            data = _structure_json(f"{name}, {word}", atoms, shown)
            options = {"height": 150, "theme": "light", "orient_frames": both}
            if side_on is not None:  # the viewer keeps the side-on turn (lab frame); no cell is drawn
                data["periodic"] = True
                del options["orient_frames"]
            mounts.append(
                f"AlchemiViewer.mountStructure(document.getElementById('{slot}'),"
                f"{_json_for_script(data)},{_json_for_script(options)});"
            )
    rows = (len(names) + 1) // 2
    return _iframe(
        f"<div class='av-structure av-light a08-root'><div class='a08-grid'>{''.join(cards)}</div></div>",
        "".join(mounts),
        title=words["title"],
        height=rows * 220,
    )


def show_reactions(reactants, products, reaction_names) -> None:
    """Show the reactant and the product of each reaction side by side in 3D."""

    _display_html(reactions_markup(reactants, products, reaction_names))


def paths_rows(paths, reaction_names) -> tuple[list[str], list[list[Any]]]:
    """Header and rows of the paths table: one row per path, its images and atoms."""

    images = path_images(paths)
    names = _names(reaction_names, len(images))
    words = LABELS["paths"]
    rows = [[name, len(frames), len(frames[0])] for name, frames in zip(names, images)]
    return [words["path"], words["images"], words["atoms"]], rows


def paths_player_markup(paths, reaction_names) -> str:
    """The iframe that plays through the images of every path, one card per path."""

    from .viewers import _json_for_script

    images = path_images(paths)
    names = _names(reaction_names, len(images))
    longest = max(len(frames) for frames in images)
    items = []
    for name, frames in zip(names, images):
        side_on = _side_on_turn(frames[0].positions, frames[-1].positions)
        turn = side_on or _view_frame(frames[0].positions)
        shift = _LAB_BOX / 2 if side_on is not None else 0.0
        shown = [np.round(turn(frame.positions) + shift, 4).tolist() for frame in frames]
        shown += [shown[-1]] * (longest - len(shown))  # a shorter path rests on its last image
        items.append(
            {
                "name": name,
                "atom_count": len(frames[0]),
                "symbols": frames[0].get_chemical_symbols(),
                # a side-on path: a cell keeps the player on the lab frame, the path in its middle; no edges are drawn
                "cell": (np.eye(3) * _LAB_BOX).tolist() if side_on is not None else None,
                "cell_edges": [],
                "frames": shown,
            }
        )
    # No forces: element colours, no force readout. The counter reads "Image 1 / 8"; one turn per
    # path from all its images; bonds form and break smoothly; the framing covers every image.
    options = {
        "height": 200,
        "frame_interval_ms": 400,
        "step_word": LABELS["paths"]["image"],
        "orient": "all",
        "dynamic_bonds": True,
        "fit_all_frames": True,
        "theme": "light",
    }
    mount = (
        "AlchemiViewer.mountPlayer(document.getElementById('root'),"
        f"{_json_for_script(items)},{_json_for_script(options)});"
    )
    return _iframe("", mount, title=LABELS["paths"]["title"], height=330)


# ---------------------------------------------------------------------------
# The NEB log
# ---------------------------------------------------------------------------

FINISHED = 2  # status of a path that has left the climbing stage


def read_neb_log(neb_log) -> dict[int, dict[str, np.ndarray]]:
    """Read the diagnostics CSV of an NEB run: per path, its steps, forces and statuses.

    The file holds one row per path per logged step. A path that has finished
    keeps its row in every later step, so the rows after its stop repeat it.
    """

    path = Path(str(neb_log))
    if not path.is_file():
        raise FileNotFoundError(f"neb_log {path} does not exist; it is the diagnostics file of the NEB run")
    table: dict[int, dict[str, list]] = {}
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"step", "group_idx", "status", "fmax"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"neb_log {path.name} has no column {min(missing)}; it is not an NEB diagnostics file")
        for row in reader:
            entry = table.setdefault(int(float(row["group_idx"])), {"step": [], "fmax": [], "status": []})
            entry["step"].append(int(float(row["step"])))
            entry["fmax"].append(float(row["fmax"]))
            entry["status"].append(int(float(row["status"])))
    return {k: {name: np.asarray(v) for name, v in entry.items()} for k, entry in sorted(table.items())}


def neb_log_data(neb_log, reaction_names) -> list[dict[str, Any]]:
    """Per path: its name, steps and forces up to its stop, the stop step and the force there.

    The stop is the first row at which the path is finished; a path that the
    run's step budget cut off stops at its last row.
    """

    log = read_neb_log(neb_log)
    names = _names(reaction_names, len(log))
    out = []
    for name, entry in zip(names, log.values()):
        finished = np.flatnonzero(entry["status"] >= FINISHED)
        last = int(finished[0]) if finished.size else len(entry["step"]) - 1
        out.append(
            {
                "name": name,
                "steps": entry["step"][: last + 1],
                "force": entry["fmax"][: last + 1],
                "stop_step": int(entry["step"][last]),
                "stop_force": float(entry["fmax"][last]),
            }
        )
    return out


def neb_log_rows(neb_log, reaction_names) -> tuple[list[str], list[list[Any]]]:
    """Header and rows of the table under the plot: path, stop step, force there."""

    words = LABELS["neb_log"]
    rows = [[d["name"], d["stop_step"], f"{d['stop_force']:.4f}"] for d in neb_log_data(neb_log, reaction_names)]
    return [words["path"], words["step"], words["force"]], rows


@_in_course_style
def build_neb_log_figure(neb_log, reaction_names):
    """One panel per path: its force against the step, with a dot where the path stopped."""

    data = neb_log_data(neb_log, reaction_names)
    words = LABELS["neb_log"]
    figure, axes = _panels(len(data))
    low = min(float(np.min(d["force"][d["force"] > 0])) for d in data if np.any(d["force"] > 0))
    high = max(float(np.max(d["force"])) for d in data)
    for axis, d in zip(axes, data):
        axis.plot(d["steps"], d["force"], color=GREY, linewidth=1.4)
        axis.plot([d["stop_step"]], [d["stop_force"]], "o", color=GREEN, markersize=6, zorder=3)
        axis.set_yscale("log")
        axis.set_ylim(low * 0.6, high * 1.6)
        axis.set_xlim(left=0)
        axis.set_title(_title(d["name"]))
        axis.set_xlabel(words["xlabel"])
    axes[0].set_ylabel(words["ylabel"])
    for axis in axes[1:]:
        axis.tick_params(labelleft=False)
    return figure


# ---------------------------------------------------------------------------
# Energy profiles
# ---------------------------------------------------------------------------


def profile_data(relaxed_paths, path_energy, reaction_names, barriers, converged) -> list[dict[str, Any]]:
    """Per path: energies of its images relative to the first, kcal/mol, its barrier and flag.

    ``path_energy`` holds one value per image in eV, (n,) or (n, 1), in the
    order of the batch; ``barriers`` one value per path in eV; ``converged``
    one true or false per path.
    """

    counts = images_per_path(relaxed_paths)
    names = _names(reaction_names, len(counts))
    energy = _flat(path_energy)
    if energy.size != sum(counts):
        raise ValueError(f"path_energy has {energy.size} values; relaxed_paths has {sum(counts)} images")
    barrier = _flat(barriers)
    flags = _array(converged).reshape(-1) if not isinstance(converged, (list, tuple)) else np.asarray(
        [bool(_array(v).reshape(-1)[0]) for v in converged]
    )
    for label, values in (("barriers", barrier), ("converged", flags)):
        if values.size != len(counts):
            raise ValueError(f"{label} has {values.size} values; there are {len(counts)} paths")
    out, start = [], 0
    for k, (name, count) in enumerate(zip(names, counts)):
        relative = (energy[start : start + count] - energy[start]) * KCAL_PER_EV
        top = 1 + int(np.argmax(relative[1:-1])) if count > 2 else int(np.argmax(relative))
        out.append(
            {
                "name": name,
                "energy": relative,
                "top": top,
                "barrier": float(barrier[k]) * KCAL_PER_EV,
                "converged": bool(flags[k]),
            }
        )
        start += count
    return out


@_in_course_style
def build_energy_profiles_figure(relaxed_paths, path_energy, reaction_names, barriers, converged):
    """One panel per path: the energy of each image relative to the reactant, in kcal/mol."""

    data = profile_data(relaxed_paths, path_energy, reaction_names, barriers, converged)
    words = LABELS["profiles"]
    figure, axes = _panels(len(data), height=3.2, max_columns=2)
    for axis, d in zip(axes, data):
        images = np.arange(len(d["energy"]))
        axis.plot(images, d["energy"], "-o", color=GREY, linewidth=1.4, markersize=4)
        axis.plot([d["top"]], [d["energy"][d["top"]]], "o", color=GREEN, markersize=7, zorder=3)
        state = words["converged"] if d["converged"] else words["not_converged"]
        axis.set_title(_title(d["name"], words["barrier"].format(barrier=d["barrier"]) + ", " + state))
        axis.set_xlabel(words["xlabel"])
        axis.set_xticks(images if len(images) <= 12 else images[:: max(1, len(images) // 6)])
    axes[0].set_ylabel(words["ylabel"])
    return figure


def profile_rows(relaxed_paths, path_energy, reaction_names, barriers, converged) -> tuple[list[str], list[list[Any]]]:
    """Header and rows of the table under the plot: path, barrier, converged yes or no, and a note.

    A path that is not converged is marked "unexpected"; its barrier is shown all the same.
    """

    words = LABELS["profiles"]
    rows = [
        [
            d["name"],
            f"{d['barrier']:.2f}",
            words["yes"] if d["converged"] else words["no"],
            "" if d["converged"] else words["unexpected"],
        ]
        for d in profile_data(relaxed_paths, path_energy, reaction_names, barriers, converged)
    ]
    return [words["path"], words["barrier_column"], words["converged_column"], words["note_column"]], rows


# ---------------------------------------------------------------------------
# The learner's saddle table
# ---------------------------------------------------------------------------

_PATH_WORDS = ("path", "reaction", "system", "group")
_YES = {"yes", "y", "true"}
_NO = {"no", "n", "false"}


def saddle_frame(saddle_table):
    """The learner's table as a DataFrame, unchanged in content."""

    import pandas as pd

    if isinstance(saddle_table, pd.DataFrame):
        return saddle_table
    return pd.DataFrame(saddle_table)


def _answers(column) -> list[bool] | None:
    """A column as yes-or-no answers, or None when it holds anything else."""

    out = []
    for value in column:
        if isinstance(value, (bool, np.bool_)):
            out.append(bool(value))
        elif isinstance(value, str) and value.strip().lower() in _YES | _NO:
            out.append(value.strip().lower() in _YES)
        else:
            return None
    return out


def saddle_answers(frame) -> tuple[str, list[bool]] | None:
    """The column that holds the verdict, and its answers.

    A column whose name says "saddle" wins; otherwise the last column that
    holds only yes or no.
    """

    found = {str(c): a for c in frame.columns if (a := _answers(frame[c].tolist())) is not None}
    if not found:
        return None
    named = [c for c in found if "saddle" in c.lower()]
    column = named[-1] if named else list(found)[-1]
    return column, found[column]


def path_column(frame, names=None) -> str | None:
    """The column that names the path of each row, if the table has one.

    With ``names`` (the reaction names) it is the first column whose values
    are all among them. Without, it is the first text column whose name says
    path, reaction, system or group.
    """

    if names is not None:
        known = {str(n) for n in names}
        for column in frame.columns:
            values = frame[column].tolist()
            if values and all(isinstance(v, str) and v in known for v in values):
                return column
        return None
    for column in frame.columns:
        values = frame[column].tolist()
        named = any(word in str(column).lower() for word in _PATH_WORDS)
        if named and _answers(values) is None and all(isinstance(v, str) for v in values):
            return column
    # Otherwise the first text column, not yes or no, whose values each fill one block of rows, as a path name
    # does: a column called "name" is read as the path. A verdict in words ("slope", "saddle point", "slope")
    # breaks into several blocks and is not taken.
    for column in frame.columns:
        values = frame[column].tolist()
        if values and all(isinstance(v, str) for v in values) and _answers(values) is None:
            starts = [v for i, v in enumerate(values) if i == 0 or v != values[i - 1]]
            if len(starts) == len(set(starts)) and len(starts) < len(values):
                return column
    return None


def image_column(frame, path_col=None) -> str | None:
    """The column with the image number of each row: whole numbers that count each path from 0 or 1.

    A column whose name says "image" wins; otherwise the first column of
    whole numbers that counts up by one within every path.
    """

    def counts_up(column) -> bool:
        if frame[column].dtype.kind not in "iu":
            return False
        blocks = [frame[column].tolist()] if path_col is None else [
            frame.loc[frame[path_col] == value, column].tolist() for value in dict.fromkeys(frame[path_col].tolist())
        ]
        return all(sorted(b) == list(range(min(b), min(b) + len(b))) and min(b) in (0, 1) for b in blocks if b)

    candidates = [c for c in frame.columns if c != path_col and counts_up(c)]
    named = [c for c in candidates if "image" in str(c).lower()]
    return (named or candidates or [None])[0]


# Unit spellings in a column name, at its end, and the unit they mean.
_UNITS = (
    (r"ev_?per_?(a|ang|angstrom|å)|ev/(a|å)|ev_a", "eV/Å"),
    (r"cm\^?-?1|cm_?inv|inv_?cm|wavenumbers?", "cm⁻¹"),
    (r"kcal_?(per_?)?mol|kcal/mol", "kcal/mol"),
    (r"ev_?per_?(a|å)2|ev/(a|å)\^?2", "eV/Å²"),
    (r"ev", "eV"),
)


def _is_count(frame, column) -> bool:
    """True for a column of whole numbers whose name says "imag" and names no frequency or wavenumber."""

    label = str(column).lower()
    return (
        "imag" in label
        and not any(w in label for w in ("image", "freq", "cm", "wave", "lowest", "value"))
        and frame[column].dtype.kind in "iu"
    )


def saddle_header(column, frame=None, verdict=None, image=None) -> str:
    """A readable header with its unit for a column of the learner's table.

    The verdict, the image number and the count of imaginary modes get fixed
    headers. Any other name loses its underscores, and a unit spelled at its
    end (``fmax_eV_per_A``, ``lowest_freq_cm1``) goes in brackets. A force
    column with no unit in its name is in eV/Å, the model's unit.
    """

    words = LABELS["saddle"]
    if column == verdict:
        return words["verdict"]
    if column == image:
        return words["image"]
    if frame is not None and _is_count(frame, column):
        return words["count"]
    label = str(column).strip()
    unit = None
    for pattern, name in _UNITS:
        found = re.search(rf"[\s_(\[]({pattern})[)\]]?$", label, flags=re.IGNORECASE)
        if found:
            unit, label = name, label[: found.start()].rstrip()
            break
    low = label.lower().replace(" ", "_")
    if low in ("fmax", "f_max", "max_force", "largest_force", "force", "max_f", "fmax_img"):
        label, unit = words["force"], unit or "eV/Å"
    elif low in ("energy", "e"):
        label = words["energy"]
    else:
        label = re.sub(r"\bfreq\b", words["frequency"], label.replace("_", " "))
        label = re.sub(r"\beig\b", words["eigenvalue"], label)
        label = label[:1].upper() + label[1:]
    return f"{label} [{unit}]" if unit else label


def _energy_column(frame, verdict=None, image=None):
    """The learner's energy column and its factor to kcal/mol, or ``(None, None)``.

    The column ``saddle_header`` would call "Energy": a number column named
    ``energy`` or ``e``, with a unit at its end or none. eV (or no unit, the
    model's unit) converts with 23.0605 kcal/mol per eV; kcal/mol stays.
    """

    for column in frame.columns:
        if column in (verdict, image) or _is_count(frame, column) or frame[column].dtype.kind not in "fiu":
            continue
        label, unit = str(column).strip(), None
        for pattern, name in _UNITS:
            found = re.search(rf"[\s_(\[]({pattern})[)\]]?$", label, flags=re.IGNORECASE)
            if found:
                unit, label = name, label[: found.start()].rstrip()
                break
        if label.lower().replace(" ", "_") in ("energy", "e"):
            if unit in (None, "eV"):
                return column, KCAL_PER_EV
            if unit == "kcal/mol":
                return column, 1.0
    return None, None


def _relative_cell(value: float) -> str:
    """A relative energy in kcal/mol with two decimals, no "-0.00"."""

    text = LABELS["saddle"]["relative_number"].format(value=float(value))
    return text[1:] if text.startswith("-") and float(text) == 0.0 else text


def _saddle_cell(value) -> str:
    """One cell of the table as text: one format for every number that is not a whole number, no "-0.0000"."""

    if isinstance(value, (float, np.floating)):
        text = LABELS["saddle"]["number"].format(value=float(value))
        return text[1:] if text.startswith("-") and float(text) == 0.0 else text
    return str(value)


def _saddle_line(text: str) -> str:
    """One line of words above or under the table."""

    return f"<p style='margin:4px 0'>{escape(text)}</p>"


def _plain_saddle_table(frame, verdict) -> str:
    """A table with no path column: one list of rows, the verdict first, under a line that says so."""

    order = ([verdict] if verdict is not None else []) + [c for c in frame.columns if c != verdict]
    headers = [saddle_header(c, frame, verdict) for c in order]
    table = _html_table(headers, [[_saddle_cell(v) for v in row] for row in frame[order].itertuples(index=False)])
    return _saddle_line(LABELS["saddle"]["no_path"]) + table


def saddle_table_html(saddle_table) -> str:
    """The learner's table, one block of rows per path, the images in order.

    A line above the table says so when the table has no path or no image
    column. A line under it marks a path as "unexpected" when the table
    holds no yes, or more than one, for that path. The energy column, in eV
    in the learner's table, is shown relative to image 0 of its path (the
    reactant end) in kcal/mol; the learner's table itself is not changed.
    """

    frame = saddle_frame(saddle_table)
    column = path_column(frame)
    words = LABELS["saddle"]
    line = _saddle_line
    found = saddle_answers(frame)
    verdict = found[0] if found is not None else None
    if column is None:
        return _plain_saddle_table(frame, verdict)
    image = image_column(frame, column)
    # the verdict first, so it stays in view on a narrow screen; then the image number and the numbers
    first = [c for c in (verdict, image) if c is not None]
    others = first + [c for c in frame.columns if c not in (column, *first)]
    energy, factor = _energy_column(frame, verdict, image)
    head = "".join(
        f"<th style='text-align:left'>"
        f"{escape(words['relative_energy'] if c == energy else saddle_header(c, frame, verdict, image))}</th>"
        for c in others
    )
    body, notes = [], [] if image is not None else [line(words["no_image"])]
    for value in dict.fromkeys(frame[column].tolist()):  # paths in the order of the table
        block = frame[frame[column] == value]
        if image is not None:
            block = block.sort_values(image, kind="stable")
        body.append(
            f"<tr><th colspan='{len(others)}' style='text-align:left;border-top:1px solid #B8B8B8'>"
            f"{escape(str(value))}</th></tr>"
        )
        reference = float(block[energy].iloc[0]) if energy is not None else 0.0  # image 0, the first row once sorted
        for row in block[others].itertuples(index=False):
            cells = [
                _relative_cell((float(v) - reference) * factor) if c == energy else _saddle_cell(v)
                for c, v in zip(others, row)
            ]
            # the row marked yes stands out (educator, 29 Nov): a light green background and bold text
            yes = verdict is not None and (_answers([dict(zip(others, row))[verdict]]) or [False])[0]
            opening = "<tr style='background:rgba(118,185,0,0.12);font-weight:bold'>" if yes else "<tr>"
            body.append(opening + "".join(f"<td style='text-align:left'>{escape(t)}</td>" for t in cells) + "</tr>")
        if found is not None:
            count = sum(_answers(block[found[0]].tolist()) or [])
            if count == 0:
                notes.append(line(words["none"].format(path=value)))
            elif count > 1:
                notes.append(line(words["several"].format(path=value, count=count)))
    table = f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
    return table + "".join(notes)


# ---------------------------------------------------------------------------
# A barrier in a material: one periodic path (section 4). Cell-aware; the molecular views above are unchanged.
# ---------------------------------------------------------------------------


def _first_cell(batch) -> tuple[np.ndarray, np.ndarray]:
    """The cell (3, 3) in Å and the pbc flags (3,) of the first image; the cell is the same on every image."""

    cell = _array(batch.cell).reshape(-1, 3, 3)[0].astype(float)
    pbc = _array(batch.pbc).reshape(-1, 3)[0].astype(bool)
    return cell, pbc


def minimum_image_steps(positions: list[np.ndarray], cell: np.ndarray, pbc: np.ndarray) -> np.ndarray:
    """Length of each link between consecutive images, in Å, with minimum-image displacements.

    Images between the ends can lie outside the cell, and an end can sit on
    the other side of a cell face; a plain difference then jumps by a lattice
    vector. Each displacement is taken to the nearest periodic copy along the
    periodic directions (exact for the orthogonal cells used here).
    """

    inverse = np.linalg.inv(cell)
    steps = []
    for first, second in zip(positions[:-1], positions[1:]):
        fractional = (second - first) @ inverse
        fractional[:, pbc] -= np.round(fractional[:, pbc])
        steps.append(float(np.linalg.norm(fractional @ cell)))
    return np.asarray(steps)


def hop_profile_data(hop_path) -> dict[str, Any]:
    """Energy of every image relative to the first, in eV, against the minimum-image path length in Å.

    ``hop_path`` is the one-path ``Batch`` the NEB returned; it carries the
    energy of each image from the run (eV).
    """

    frames = path_images(hop_path)
    if len(frames) != 1:
        raise ValueError(f"hop_path holds {len(frames)} paths; it should hold the one path of the hop")
    images = frames[0]
    cell, pbc = _first_cell(hop_path)
    energy = _flat(hop_path["energy"] if hasattr(hop_path, "__getitem__") else hop_path.energy).astype(float)
    if energy.size != len(images):
        raise ValueError(f"hop_path carries {energy.size} energies for {len(images)} images")
    relative = energy - energy[0]
    along = np.concatenate([[0.0], np.cumsum(minimum_image_steps([a.positions for a in images], cell, pbc))])
    top = 1 + int(np.argmax(relative[1:-1])) if len(images) > 2 else int(np.argmax(relative))
    return {"length": along, "energy": relative, "top": top}


@_in_course_style
def build_vacancy_hop_figure(hop_path, hop_barrier):
    """The energy along the hop, relative to the first image, in eV, against the minimum-image path length."""

    data = hop_profile_data(hop_path)
    words = LABELS["hop"]
    figure, axes = _panels(1, height=3.2)
    axis = axes[0]
    axis.plot(data["length"], data["energy"], "-o", color=GREY, linewidth=1.4, markersize=4)
    axis.plot([data["length"][data["top"]]], [data["energy"][data["top"]]], "o", color=GREEN, markersize=7, zorder=3)
    axis.set_title(words["title"].format(barrier=float(_flat(hop_barrier)[0])))
    axis.set_xlabel(words["xlabel"])
    axis.set_ylabel(words["ylabel"])
    return figure


HOP_GREEN = "#76B900"  # the hopping atom: the kit's colour for the thing that changes
HOP_GHOST = "#FFFFFF"  # the vacant site: a see-through white sphere
HOP_GHOST_OPACITY = 0.55
HOP_LATTICE_SCALE = 0.35  # atoms away from the hop: drawn at this fraction of their size
HOP_FRONT_SCALE = 0.2  # atoms in front of the plane of the hop
HOP_LEAN = 24.0  # degrees: the plane of the hop leans back to face the camera, which looks about 23° down


def _minimum_image(vectors: np.ndarray, cell: np.ndarray, pbc: np.ndarray) -> np.ndarray:
    """Vectors (..., 3) taken to their nearest periodic copy along the periodic directions."""

    fractional = np.asarray(vectors, dtype=float) @ np.linalg.inv(cell)
    fractional[..., pbc] -= np.round(fractional[..., pbc])
    return fractional @ cell


def hop_view_data(hop_path) -> dict[str, Any]:
    """The part of the crystal around the hop, turned to face the camera, for the 3D views.

    The hopping atom is the one that moves farthest between the first and the last image (minimum image).
    Every atom is kept. ``scale`` is 1 for the atoms within one lattice constant of either site, in the lattice
    plane that holds both sites and the plane behind it, and ``HOP_LATTICE_SCALE`` for the rest, which are
    drawn small so they read as lattice points and do not hide the hop. ``box`` is the cell, centred on the hop.
    The turn puts the hop across the screen and that plane facing the camera. ``vacancy`` is the empty site in every image: the end site of the hop
    at the start, the start site at the end, mirrored through the middle of the hop on the way.
    """

    images = path_images(hop_path)[0]
    cell, pbc = _first_cell(hop_path)
    frames = np.asarray([a.positions for a in images], dtype=float)
    travel = np.linalg.norm(_minimum_image(frames[-1] - frames[0], cell, pbc), axis=1)
    hop = int(np.argmax(travel))
    start = frames[0, hop]
    middle = start + _minimum_image(frames[-1, hop] - start, cell, pbc) / 2
    rel = _minimum_image(frames - middle, cell, pbc)  # every atom of every image, near the middle of the hop
    track = rel[:, hop]
    across = track[-1] - track[0]
    length = float(np.linalg.norm(across))
    across = across / length if length > 0 else np.array([1.0, 0.0, 0.0])
    # facing the camera: the cell axis most nearly square to the hop (a cube axis for a <110> hop in fcc)
    axes = cell / np.linalg.norm(cell, axis=1, keepdims=True)
    normal = axes[int(np.argmin(np.abs(axes @ across)))]
    normal = normal - (normal @ across) * across
    normal = normal / np.linalg.norm(normal)
    up = np.cross(across, normal)  # (across, normal, up) is right-handed; -normal points at the camera
    c, s = np.cos(np.radians(HOP_LEAN)), np.sin(np.radians(HOP_LEAN))
    turn = np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]]) @ np.vstack([across, normal, up])
    plane = rel @ np.vstack([across, normal, up]).T  # depth along the plane normal, before the lean
    turned = rel @ turn.T
    lattice = length * np.sqrt(2.0) if length > 0 else 1.0  # fcc: a nearest-neighbour hop is a / sqrt(2)
    sites = plane[[0, -1], hop]
    near = np.min(np.linalg.norm(plane[0][:, None, :] - sites[None], axis=2), axis=1) <= 1.02 * lattice
    depth = plane[0][:, 1]
    behind = (depth >= -0.25 * lattice) & (depth <= 0.75 * lattice)  # the plane of the hop and the one behind it
    focus = (near & behind) | (np.arange(len(travel)) == hop)
    front = depth < -0.25 * lattice  # between the hop and the camera: smaller still, so the hop shows through
    scale = np.where(focus, 1.0, np.where(front, HOP_FRONT_SCALE, HOP_LATTICE_SCALE))
    vacancy = turned[0, hop] + turned[-1, hop] - turned[:, hop]
    # the periodic cell as a box centred on the middle of the hop, where the minimum image puts every atom,
    # in the same turned frame: its twelve edges as (start, end) pairs
    corners = (np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float) - 0.5) @ cell @ turn.T
    box = [(corners[a], corners[b]) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
    return {
        "symbols": images[0].get_chemical_symbols(),
        "frames": turned,
        "hop": hop,
        "vacancy": vacancy,
        "atom_count": len(images[0]),
        "scale": scale,
        "box": np.asarray(box),
    }


# Colours the hopping atom and draws the vacant site in a course viewer view, after the view is built. It
# reads the view's own fields (base colours, sizes, parts, setFrameAt), so it follows the turn and the play.
_HOP_JS = """
function a08Hop(getView, hop, ghost, green, ghostColor, opacity) {
  var T = window.THREE;
  (function wait() {
    var v = getView();
    if (!v) { requestAnimationFrame(wait); return; }
    v.base[hop] = new T.Color(green);
    var mesh = new T.InstancedMesh(new T.SphereGeometry(1, 32, 20),
      new T.MeshPhongMaterial({ color: ghostColor, transparent: true, opacity: opacity, depthWrite: false }), 1);
    mesh.frustumCulled = false; mesh.position.copy(v.pivotC); mesh.quaternion.copy(v.q);
    v.scene.add(mesh); v.parts.push(mesh);
    var G = ghost.map(function (p) { return [p[0], p[2], -p[1]]; });  // the viewer's lab frame
    var r = 0.9 * v.size[hop], M = new T.Matrix4(), c = v.pivotC, own = v.setFrameAt;
    v.setFrameAt = function (u) {
      own.call(v, u);
      var last = G.length - 1; u = Math.max(0, Math.min(u, last));
      var f = Math.floor(u), t = u - f, a = G[f], b = G[Math.min(f + 1, last)];
      M.makeScale(r, r, r).setPosition(a[0] + (b[0] - a[0]) * t - c.x, a[1] + (b[1] - a[1]) * t - c.y, a[2] + (b[2] - a[2]) * t - c.z);
      mesh.setMatrixAt(0, M); mesh.instanceMatrix.needsUpdate = true; v.dirty = true;
    };
    v.setColorMode(v.colorMode);  // redraws the current frame: new colour, the site placed
  })();
}
"""


def vacancy_hop_player_markup(hop_path) -> str:
    """The iframe with the two ends of the hop and a player through its images (lab frame).

    All atoms are drawn inside the copper cell box (``hop_view_data``): those around the hop at full size,
    the rest small; the hopping atom is green and the vacant site is a see-through white sphere.
    """

    from .viewers import _json_for_script

    data = hop_view_data(hop_path)
    words = LABELS["hop"]
    shift = _LAB_BOX / 2  # the player takes the lab frame from a cell: the atoms sit in the middle of this box
    frames = np.round(data["frames"] + shift, 4)
    vacancy = np.round(data["vacancy"] + shift, 4)
    edges = [{"start": np.round(a + shift, 4).tolist(), "end": np.round(b + shift, 4).tolist()} for a, b in data["box"]]
    scale = data["scale"].tolist()
    item = {
        "name": words["name"],
        "atom_count": data["atom_count"],
        "symbols": data["symbols"],
        "cell": (np.eye(3) * _LAB_BOX).tolist(),
        "cell_edges": edges,  # the copper cell, centred on the hop
        "atom_scale": scale,
        "periodic": True,
        "frames": frames.tolist(),
    }
    options = {
        "height": 260,
        "frame_interval_ms": 400,
        "step_word": LABELS["paths"]["image"],
        "fit_all_frames": True,
        "theme": "light",
    }
    hop, look = _json_for_script(data["hop"]), f"'{HOP_GREEN}','{HOP_GHOST}',{HOP_GHOST_OPACITY}"
    mounts = []
    for slot, k, word in (("hop-start", 0, words["initial"]), ("hop-end", -1, words["final"])):
        structure = {
            "name": f"{words['name']}, {word}",
            "formula": "",
            "atom_count": len(data["symbols"]),
            "symbols": data["symbols"],
            "positions": frames[k].tolist(),
            "periodic": True,  # lab frame: the view keeps this turn
            "cell": None,
            "cell_edges": edges,  # the copper cell, centred on the hop
            "atom_scale": scale,
        }
        mounts.append(
            f"(function(){{var s=AlchemiViewer.mountStructure(document.getElementById('{slot}'),"
            f"{_json_for_script(structure)},{_json_for_script({'height': 150, 'theme': 'light'})});"
            f"a08Hop(function(){{return s.view;}},{hop},{_json_for_script([vacancy[k].tolist()])},{look});}})();"
        )
    mounts.append(
        "(function(){var p=AlchemiViewer.mountPlayer(document.getElementById('hop-player'),"
        f"{_json_for_script([item])},{_json_for_script(options)});"
        f"a08Hop(function(){{return p.cards[0].view;}},{hop},{_json_for_script(vacancy.tolist())},{look});}})();"
    )
    body = (
        f"<div class='av-structure av-light'><div class='av-card a08-card'><div class='av-head'><strong>"
        f"{escape(words['name'])}</strong></div><div class='a08-pair'>"
        f"<div class='a08-end'><div id='hop-start'></div><span class='av-muted'>{escape(words['initial'])}</span></div>"
        f"<div class='a08-end'><div id='hop-end'></div><span class='av-muted'>{escape(words['final'])}</span></div>"
        "</div></div></div><div id='hop-player' style='margin-top:10px'></div>"
    )
    return _iframe(body, _HOP_JS + "".join(mounts), title=words["player_title"], height=640)
