# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Figures, tables and lines behind the result helpers of Agent 06, Hooked in at every step.

The result helpers themselves, ``visualize_*``, live in
``helpers.visualize.agent06``; they draw to the course figure standard (light
only, 920 px wide, Open Sans) with what this module builds. Each ``build_*``,
``*_data`` and ``*_line`` function is free of display calls, so the tests can
read what a helper shows.

Every word on a figure or a table lives in ``LABELS``, in one place.
"""

from __future__ import annotations

import contextlib
import warnings
from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_STYLE = _PROJECT_ROOT / "shared" / "alchemi-figure.mplstyle"
DISPLAY_PX = 920
GREEN, GREY, LIGHT_GREY, INK = "#76B900", "#6F6F6F", "#B8B8B8", "#1A1A1A"
N_COMPLEXES = 3

# Energy units a learner may choose for the interaction energy: unit -> value of 1 eV in it.
UNITS = {"kcal/mol": 23.060547830619, "eV": 1.0, "kJ/mol": 96.48533212331, "Hartree": 1.0 / 27.211386245988}
LINE_DIGITS = {"Hartree": 4}  # decimals of an energy in the line under the plot; other units: 2
UNIT_SLACK = 0.01  # relative; a start value within 1 % of the reference reads as that unit
UNIT_FLOOR_EV = 0.2 / 23.060547830619  # or within 0.2 kcal/mol, whichever is larger

LABELS = {
    "interaction": {
        "xlabel": "MD step",
        "ylabel": "Interaction energy [{unit}]",
        "ylabel_no_unit": "Interaction energy",
        "run": "along the run",
        "start": "starting structure",
        "alt": "Each panel follows one complex: its interaction energy against the MD step, with a line for the starting value.",
        "line": "Mean along the run: {means} {unit}. At the starting structure: {starts} {unit}.",
    },
    "separation": {
        "xlabel": "MD step",
        "ylabel": "Distance [Å]",
        "separation": "fragment separation",
        "nearest": "nearest contact",
        "alt": "Each panel follows one complex: its fragment separation and its nearest contact against the MD step.",
        "alt_energy": "Each column follows one complex: its interaction energy above, its fragment separation and its nearest contact below, against the MD step.",
        "line": "Largest separation: {separations} Å. Largest nearest contact: {peaks} Å.",
    },
    "displacement": {
        "plain": "plain run",
        "frozen": "frozen run",
        "xlabel": "Saved frame",
        "ylabel": "Distance from start [Å]",
        "frozen_atoms": "frozen atoms",
        "free_atoms": "free atoms",
        "alt": "How far each atom moved from its start, plain run beside frozen run.",
        "line": "Largest distance from the first saved frame in the frozen run: frozen atoms {frozen} Å, free atoms {free} Å ({n_frozen} of {n_atoms} atoms frozen).",
    },
    "retired": {
        "complex": "Complex",
        "step": "Retired at step",
        "to_the_end": "ran to the end",
        "one": "{name} was retired at step {step}. The others ran to the end.",
        "none": "No complex was retired: every complex ran to the end.",
        "several": "Unexpected: {count} complexes were retired ({names}). The step retires one and lets the others run to the end.",
        "contact": "nearest contact {distance} Å",
        "contact_retired": "nearest contact {distance} Å · retired at step {step}",
    },
    "log": {
        "complex": "complex",
        "line": "The log holds {rows} records: {complexes} complexes at {steps} logged steps, steps {first} to {last}. "
        "The player shows {frames} saved frames of each complex.",
    },
    # shown in place of a result when the saved frames cannot show one
    "same_frames": "Every saved frame is the same: the store kept the last state of the run, not one state per saved step.",
}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def _array(values: Any) -> np.ndarray:
    """Return a tensor or array-like as a float NumPy array on the host."""

    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    return np.asarray(values, dtype=float)


def complex_names(n: int = N_COMPLEXES) -> list[str]:
    """Names of the complexes of the setup cell, or "complex 1" ... before it has run."""

    from . import agent06

    names = list(agent06.COMPLEX_NAMES)
    return names if len(names) == n else [f"complex {i + 1}" for i in range(n)]


def store_frames(store: Any, n_complexes: int = N_COMPLEXES) -> dict[str, Any]:
    """Read a store of saved frames.

    Returns ``positions``, a list (one entry per complex) of arrays of shape
    (frames, atoms, 3) in Å, and ``numbers``, the atomic numbers of each complex.
    The store holds every complex at every saved step, in batch order.
    """

    if not callable(getattr(store, "read", None)):
        raise TypeError(f"expected a store of saved frames with read(); found {type(store).__name__}")
    records = store.read().to_data_list()
    if not records or len(records) % n_complexes:
        raise ValueError(
            f"the store holds {len(records)} saved structures; "
            f"{n_complexes} complexes at every saved step give a multiple of {n_complexes}"
        )
    positions, numbers = [], []
    for k in range(n_complexes):
        mine = records[k::n_complexes]
        counts = {int(r.positions.shape[0]) for r in mine}
        if len(counts) != 1:
            raise ValueError("the saved frames are not in batch order: a complex changes its atom count")
        positions.append(np.stack([_array(r.positions) for r in mine]))
        numbers.append(np.asarray(_array(mine[0].atomic_numbers), dtype=int).reshape(-1))
    return {"positions": positions, "numbers": numbers}


def frames_all_equal(positions: list[np.ndarray]) -> bool:
    """True when a store has several frames and every one equals the first."""

    several = any(len(p) > 1 for p in positions)
    return several and all(float(np.abs(p - p[0]).max()) == 0.0 for p in positions)


@contextlib.contextmanager
def _course_style():
    """The course figure style (Open Sans, 920 px wide) for everything drawn inside."""

    import matplotlib.pyplot as plt

    from .common import register_course_fonts

    register_course_fonts()  # before the style names the course font
    with plt.style.context(str(_STYLE)):
        yield


def _show(figure, alt: str) -> None:
    """Show a figure as one picture, at most 920 px wide, with alt text."""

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


def _html_table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "".join(f"<th style='text-align:left'>{escape(str(h))}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td style='text-align:left'>{escape(str(c))}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


_PLAYER_HEIGHT = 230  # px, the panel of each complex; the iframe grows to the player's height


def player_html(
    frames: dict[str, Any],
    names: list[str],
    *,
    frame_interval_ms: int = 80,
    readouts: list[list[str]] | None = None,
    retired_from: list[int | None] | None = None,
) -> str:
    """One document with a panel per complex, a play button and a slider over the saved frames.

    The panels share one frame index, so the complexes are shown at the same
    saved step. The only words in the player are the names of the complexes.
    Drawn by the course viewer (``shared/alchemi-viewer``): playback eases
    between saved frames and stops at the last one; each panel is framed so
    the complex stays in view over every frame.

    With ``readouts`` (one list of strings per complex, one string per saved
    frame) each panel shows the string of the frame on screen in a line under
    its name. With ``retired_from`` (one saved-frame index or None per complex)
    the name and the line of a complex turn grey from that frame on.
    """

    from ase.data import chemical_symbols

    from . import viewers_three as three
    from .viewers import _json_for_script

    items = []
    for name, positions, numbers in zip(names, frames["positions"], frames["numbers"], strict=True):
        items.append(
            {
                "name": name,
                "symbols": [chemical_symbols[int(z)] for z in numbers],
                "frames": [np.round(np.asarray(frame, dtype=float), 4).tolist() for frame in positions],
                "cell": None,
                "cell_edges": [],
            }
        )
    options = {
        "height": _PLAYER_HEIGHT,
        "frame_interval_ms": int(frame_interval_ms),
        "step_word": "",
        "fit_all_frames": True,
        "theme": "light",
    }
    mount = (
        "AlchemiViewer.mountPlayer(document.getElementById('root'),"
        f"{_json_for_script(items)},{_json_for_script(options)});"
        + _ROW_SCRIPT
    )
    if readouts is not None:
        stopped = retired_from if retired_from is not None else [None] * len(items)
        mount += _READOUT_SCRIPT.replace("READOUTS", _json_for_script(readouts)).replace(
            "RETIRED", _json_for_script(stopped)
        )
    mount += three._THEME_TO_BODY + three._AUTO_HEIGHT
    return three._viewer_document("<div id='root'></div>", mount)


# All panels in one row down to 560 px wide, two columns below; the course viewer drops to two
# columns from 760 px, which splits three complexes over two rows in a notebook cell.
_ROW_SCRIPT = (
    "(function(){var st=document.createElement('style');st.textContent="
    "'@media (max-width: 760px){.av-grid{grid-template-columns:repeat(var(--av-cols,3),minmax(0,1fr))}}"
    "@media (max-width: 560px){.av-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}';"
    "document.head.appendChild(st);})();"
)


# One line per panel, under its name, that follows the frame on screen. The player's counter reads "<frame> / <frames>"
# (no step word), so the frame shown is read from it; the course viewer itself is not changed.
_READOUT_SCRIPT = (
    "(function(){var R=READOUTS,S=RETIRED;var root=document.getElementById('root');"
    "var api=AlchemiViewer.players[AlchemiViewer.players.length-1];"
    "var st=document.createElement('style');"
    "st.textContent='.av-card.is-retired .av-head strong,.av-card.is-retired .av-contact{color:var(--av-mute)}';"
    "document.head.appendChild(st);"
    "var outs=api.cards.map(function(c){var d=document.createElement('div');d.className='av-readout av-contact';"
    "d.style.margin='0';c.head.appendChild(d);return d;});"
    "var counter=root.querySelector('.av-step');var last=-1;"
    "var update=function(){var m=/(\\d+)/.exec(counter.textContent||'');if(!m)return;var f=Number(m[1])-1;"
    "if(f===last)return;last=f;api.cards.forEach(function(c,i){var r=R[i]||[];"
    "outs[i].textContent=r.length?r[Math.min(f,r.length-1)]:'';"
    "c.card.classList.toggle('is-retired',S[i]!==null&&S[i]!==undefined&&f>=S[i]);});};"
    "new MutationObserver(update).observe(counter,{childList:true,characterData:true,subtree:true});"
    "var slider=root.querySelector('.av-slider');if(slider)slider.addEventListener('input',update);update();})();"
)


def _player(frames: dict[str, Any], names: list[str], **readout: Any):
    """The player of the saved frames as a notebook output, at most 920 px wide."""

    from IPython.display import HTML

    document = player_html(frames, names, **readout)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # IPython suggests IFrame for the player's srcdoc
        return HTML(
            f'<iframe title="{escape(", ".join(names), quote=True)}" srcdoc="{escape(document, quote=True)}" '
            f'style="display:block;width:100%;max-width:{DISPLAY_PX}px;height:{_PLAYER_HEIGHT + 90}px;border:0;'
            'background:transparent;" loading="eager"></iframe>'
        )


def _show_player(store: Any, stop_step: Any = None) -> None:
    """Show the player of a store; with ``stop_step`` each panel also shows its nearest contact and retirement."""

    from IPython.display import Markdown, display

    frames = store_frames(store)
    if frames_all_equal(frames["positions"]):
        display(Markdown(LABELS["same_frames"]))
        return
    readout = {} if stop_step is None else retired_readouts(frames["positions"], stop_step)
    display(_player(frames, complex_names(), **readout))


def nearest_contact_frames(positions: list[np.ndarray]) -> list[np.ndarray] | None:
    """Nearest contact of each complex at each saved frame, in Å, as the separation step defines it.

    Uses the fragment split of ``prepare_complexes``; None before it has run.
    """

    from . import agent06
    from .agent06_check import _distances  # the lesson's one definition of the two distances

    sizes = list(agent06.FRAGMENT_A_SIZES)
    if len(sizes) != len(positions):
        return None
    return [
        _distances(np.asarray(p, dtype=float), np.ones((np.asarray(p).shape[1], 1)), int(split))[1]
        for p, split in zip(positions, sizes)
    ]


def retired_readouts(positions: list[np.ndarray], stop_step: Any) -> dict[str, Any]:
    """Per complex and saved frame, the line under its panel, and the frame from which a retired complex stands still."""

    from .agent06_check import still_from

    contacts = nearest_contact_frames(positions)
    if contacts is None:
        return {}
    steps = _array(stop_step).reshape(-1)
    labels = LABELS["retired"]
    readouts, retired_from = [], []
    for k, (p, near) in enumerate(zip(positions, contacts)):
        stopped = still_from(np.asarray(p, dtype=float)) if k < len(steps) and steps[k] >= 0 else None
        retired_from.append(stopped)
        lines = []
        for f, d in enumerate(near):
            if stopped is not None and f >= stopped:
                lines.append(labels["contact_retired"].format(distance=f"{d:.2f}", step=int(steps[k])))
            else:
                lines.append(labels["contact"].format(distance=f"{d:.2f}"))
        readouts.append(lines)
    return {"readouts": readouts, "retired_from": retired_from}


# --------------------------------------------------------------------------
# the log
# --------------------------------------------------------------------------


def log_line(table, store: Any) -> str:
    """The line under the log: records, logged steps, first and last step, and the saved frames per complex."""

    steps = sorted(set(int(v) for v in table["step"])) if "step" in table.columns else []
    complexes = table["graph_idx"].nunique() if "graph_idx" in table.columns else N_COMPLEXES
    frames = store_frames(store)["positions"][0].shape[0]
    return LABELS["log"]["line"].format(
        rows=len(table),
        complexes=complexes,
        steps=len(steps),
        first=steps[0] if steps else "-",
        last=steps[-1] if steps else "-",
        frames=frames,
    )


def log_table(plain_log: Any):
    """The log as a DataFrame; takes a DataFrame or the path of the CSV file."""

    import pandas as pd

    if isinstance(plain_log, pd.DataFrame):
        table = plain_log.copy()
    elif isinstance(plain_log, (str, Path)):
        table = pd.read_csv(plain_log)
    else:
        raise TypeError(
            f"plain_log should be a DataFrame or the path of the log file; found {type(plain_log).__name__}"
        )
    # The log writes counters as floats (step 10.0, status 0.0): show them as whole numbers.
    for column in ("step", "graph_idx", "status"):
        if column in table.columns:
            values = pd.to_numeric(table[column], errors="coerce")
            if np.isfinite(values).all() and (values == values.round()).all():
                table[column] = values.astype("int64")
    if "graph_idx" in table.columns:
        names = complex_names()
        index = table["graph_idx"].astype(int)
        if index.between(0, len(names) - 1).all():
            table.insert(
                list(table.columns).index("graph_idx") + 1,
                LABELS["log"]["complex"],
                [names[i] for i in index],
            )
    return table


# --------------------------------------------------------------------------
# interaction energy
# --------------------------------------------------------------------------


def _listed(values, digits: int = 1) -> str:
    """Numbers as "a, b and c"."""

    words = [f"{float(v):.{digits}f}" for v in values]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def read_unit(start_values, reference_ev) -> str | None:
    """The energy unit of ``start_values``, read from their ratio to the same values in eV.

    ``reference_ev`` holds the interaction energy of each complex at its
    starting structure in eV. Returns "kcal/mol", "eV", "kJ/mol" or "Hartree" when every
    complex agrees with the reference in that unit, and None otherwise.
    """

    values = _array(start_values).reshape(-1)
    reference = _array(reference_ev).reshape(-1)
    if values.shape != reference.shape or not np.isfinite(values).all():
        return None
    for unit, factor in UNITS.items():
        slack = np.maximum(UNIT_SLACK * np.abs(reference), UNIT_FLOOR_EV) * factor
        if np.all(np.abs(values - reference * factor) <= slack):
            return unit
    return None


def interaction_data(saved_step, interaction_energy, start_interaction_energy) -> dict[str, Any]:
    """Check and return the plotted arrays, the unit and the mean of each complex along the run."""

    from . import agent06

    step = _array(saved_step).reshape(-1)
    energy, start = _array(interaction_energy), _array(start_interaction_energy).reshape(-1)
    if energy.ndim != 2 or energy.shape[0] != step.shape[0] or energy.shape[1] != start.shape[0]:
        raise ValueError(
            "expected saved_step (saved steps,), interaction_energy (saved steps, complexes) and "
            f"start_interaction_energy (complexes,); found {step.shape}, {energy.shape} and {start.shape}"
        )
    if not (np.isfinite(energy).all() and np.isfinite(start).all()):
        raise ValueError("interaction_energy or start_interaction_energy holds values that are not finite")
    reference = list(agent06.START_INTERACTION_EV)
    return {
        "step": step,
        "energy": energy,
        "start": start,
        "names": complex_names(energy.shape[1]),
        "unit": read_unit(start, reference) if len(reference) == start.shape[0] else None,
        "mean": energy.mean(axis=0),
    }


def interaction_line(data: dict[str, Any]) -> str:
    """The line under the plot: the mean of each complex along the run and its starting value."""

    digits = LINE_DIGITS.get(data["unit"], 2)
    return LABELS["interaction"]["line"].format(
        means=_listed(data["mean"], digits), starts=_listed(data["start"], digits), unit=data["unit"] or ""
    ).replace(" .", ".")


def build_interaction_figure(saved_step, interaction_energy, start_interaction_energy):
    """One panel per complex: interaction energy against the MD step, a dashed line at the starting value."""

    return _interaction_figure(interaction_data(saved_step, interaction_energy, start_interaction_energy))


def _interaction_figure(data: dict[str, Any]):
    import matplotlib.pyplot as plt

    labels = LABELS["interaction"]
    count = len(data["names"])
    with _course_style():
        figure, axes = plt.subplots(1, count, figsize=(9.2, 3.6), sharey=True, squeeze=False)
        for k, axis in enumerate(axes[0]):
            axis.plot(data["step"], data["energy"][:, k], color=GREEN, label=labels["run"])
            axis.axhline(data["start"][k], color=INK, linestyle="--", linewidth=1.0, label=labels["start"])
            axis.set_title(data["names"][k])
            axis.set_xlabel(labels["xlabel"])
        axes[0][0].set_ylabel(
            labels["ylabel"].format(unit=data["unit"]) if data["unit"] else labels["ylabel_no_unit"]
        )
        axes[0][0].legend(loc="upper left")
    return figure


# --------------------------------------------------------------------------
# separation
# --------------------------------------------------------------------------


def separation_data(saved_step, separation, nearest_contact, interaction_energy=None) -> dict[str, Any]:
    """Check and return the plotted arrays and the largest nearest contact of each complex."""

    step = _array(saved_step).reshape(-1)
    sep, near = _array(separation), _array(nearest_contact)
    if sep.ndim != 2 or sep.shape != near.shape or sep.shape[0] != step.shape[0]:
        raise ValueError(
            "expected saved_step (saved steps,) and separation and nearest_contact "
            f"(saved steps, complexes); found {step.shape}, {sep.shape} and {near.shape}"
        )
    if not (np.isfinite(sep).all() and np.isfinite(near).all()):
        raise ValueError("separation or nearest_contact holds values that are not finite")
    energy = None
    if interaction_energy is not None:
        energy = _array(interaction_energy)
        if energy.shape != sep.shape:
            raise ValueError(
                f"interaction_energy has shape {energy.shape}; on the same saved steps it has shape {sep.shape}"
            )
    peak_index = near.argmax(axis=0)
    return {
        "step": step,
        "separation": sep,
        "nearest_contact": near,
        "interaction_energy": energy,
        "names": complex_names(sep.shape[1]),
        "peak_step": step[peak_index],
        "peak": near.max(axis=0),
        "largest_separation": sep.max(axis=0),
    }


def separation_line(data: dict[str, Any]) -> str:
    """The line under the plot: the largest separation and the largest nearest contact of each complex."""

    return LABELS["separation"]["line"].format(
        separations=_listed(data["largest_separation"], 2), peaks=_listed(data["peak"], 2)
    )


def _distance_panel(axis, data: dict[str, Any], k: int) -> None:
    labels = LABELS["separation"]
    axis.plot(data["step"], data["separation"][:, k], color=GREY, label=labels["separation"])
    axis.plot(data["step"], data["nearest_contact"][:, k], color=GREEN, label=labels["nearest"])
    axis.set_xlabel(labels["xlabel"])


def build_separation_figure(saved_step, separation, nearest_contact, interaction_energy=None):
    """One column per complex: fragment separation and nearest contact against the MD step.

    With ``interaction_energy`` a row above shows it on the same steps.
    """

    return _separation_figure(separation_data(saved_step, separation, nearest_contact, interaction_energy))


def _separation_figure(data: dict[str, Any]):
    import matplotlib.pyplot as plt

    labels = LABELS["separation"]
    count = len(data["names"])
    with _course_style():
        if data["interaction_energy"] is None:
            figure, axes = plt.subplots(1, count, figsize=(9.2, 3.6), sharey=True, squeeze=False)
            distance_axes = axes[0]
        else:
            figure, axes = plt.subplots(
                2, count, figsize=(9.2, 5.6), sharex=True, sharey="row", squeeze=False
            )
            distance_axes = axes[1]
            for k, axis in enumerate(axes[0]):
                axis.plot(data["step"], data["interaction_energy"][:, k], color=INK)
            axes[0][0].set_ylabel(LABELS["interaction"]["ylabel_no_unit"])
        from matplotlib.ticker import MaxNLocator

        for k, axis in enumerate(distance_axes):
            _distance_panel(axis, data, k)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))  # 17 px step numbers stay apart
        for k, axis in enumerate(axes[0]):
            axis.set_title(data["names"][k])
        distance_axes[0].set_ylabel(labels["ylabel"])
        handles, names = distance_axes[0].get_legend_handles_labels()
        figure.legend(handles, names, loc="outside upper center", ncol=len(names))
    return figure


# --------------------------------------------------------------------------
# displacement
# --------------------------------------------------------------------------


def displacement_data(plain_store, frozen_store, frozen_mask) -> dict[str, Any]:
    """Distance of every atom from its first saved frame, for both runs.

    Returns ``plain`` and ``frozen``, arrays of shape (frames, atoms) in Å with
    the atoms in batch order, ``mask`` (atoms,), True for a frozen atom, and
    ``same_frames``, True when a store kept one state for every frame.
    """

    mask = _array(frozen_mask).astype(bool).reshape(-1)
    out: dict[str, Any] = {"mask": mask, "same_frames": False}
    for key, store in (("plain", plain_store), ("frozen", frozen_store)):
        positions = store_frames(store)["positions"]
        atoms = sum(p.shape[1] for p in positions)
        if atoms != mask.shape[0]:
            raise ValueError(
                f"frozen_mask has {mask.shape[0]} entries; the complexes have {atoms} atoms, one entry per atom"
            )
        out["same_frames"] |= frames_all_equal(positions)
        out[key] = np.concatenate([np.linalg.norm(p - p[0], axis=2) for p in positions], axis=1)
    return out


def build_displacement_figure(plain_store, frozen_store, frozen_mask):
    """Two panels, plain run and frozen run: distance of each atom from its start, by saved frame."""

    return _displacement_figure(displacement_data(plain_store, frozen_store, frozen_mask))


def _displacement_figure(data: dict[str, Any]):
    import matplotlib.pyplot as plt

    labels = LABELS["displacement"]
    mask = data["mask"]
    with _course_style():
        figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
        for axis, key in zip(axes, ("plain", "frozen")):
            moved = data[key]
            frame = np.arange(moved.shape[0])
            if (~mask).any():
                axis.plot(frame, moved[:, ~mask], color=LIGHT_GREY, linewidth=0.8)
                axis.plot([], [], color=LIGHT_GREY, label=labels["free_atoms"])
            if mask.any():
                axis.plot(frame, moved[:, mask], color=GREEN, linewidth=1.2)
                axis.plot([], [], color=GREEN, label=labels["frozen_atoms"])
            axis.set_title(labels[key])
            axis.set_xlabel(labels["xlabel"])
        axes[0].set_ylabel(labels["ylabel"])
        axes[1].legend(loc="upper left")
    return figure


def displacement_line(data: dict[str, Any]) -> str:
    """The line under the plot: the largest distance of a frozen and of a free atom in the frozen run."""

    moved, mask = data["frozen"], data["mask"]
    frozen = float(moved[:, mask].max()) if mask.any() else 0.0
    free = float(moved[:, ~mask].max()) if (~mask).any() else 0.0
    return LABELS["displacement"]["line"].format(
        frozen=f"{frozen:.3f}", free=f"{free:.3f}", n_frozen=int(mask.sum()), n_atoms=int(mask.size)
    )


# --------------------------------------------------------------------------
# retired
# --------------------------------------------------------------------------


def retired_rows(stop_step, final_status) -> list[list[Any]]:
    """One row per complex: its name and the step it was retired at, or "ran to the end"."""

    step = _array(stop_step).reshape(-1)
    status = _array(final_status).reshape(-1)
    if step.shape[0] != status.shape[0]:
        raise ValueError(
            f"stop_step has {step.shape[0]} entries and final_status {status.shape[0]}; both hold one per complex"
        )
    labels = LABELS["retired"]
    names = complex_names(step.shape[0])
    return [[names[k], int(step[k]) if step[k] >= 0 else labels["to_the_end"]] for k in range(step.shape[0])]


def retired_line(stop_step) -> str:
    """What happened, in plain words; it starts with "Unexpected" when several complexes were retired."""

    step = _array(stop_step).reshape(-1)
    labels = LABELS["retired"]
    names = complex_names(step.shape[0])
    retired = [k for k in range(step.shape[0]) if step[k] >= 0]
    if not retired:
        return labels["none"]
    if len(retired) == 1:
        return labels["one"].format(name=names[retired[0]], step=int(step[retired[0]]))
    return labels["several"].format(count=len(retired), names=", ".join(names[k] for k in retired))
