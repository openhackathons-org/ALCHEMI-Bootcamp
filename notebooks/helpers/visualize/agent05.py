# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Result helpers of agentic notebook 05, Guest model, each named ``visualize_<what it shows>``.

Each shows its result and prints one plain line with the numbers, so an agent can read the
result as text. Their docstrings name the inputs and the printed line. ``helpers.agent05``
re-exports them, so a notebook calls ``helpers.visualize_<...>(...)``.

- ``visualize_wrapped_model_outputs(aceff_model)``: what the wrapped model returns.
- ``visualize_interaction_curves(scan_labels, composed=..., wrapped=...)``: the pair-scan curves.
- ``visualize_relaxed_forces(relaxed_batch, relaxed_max_force, force_threshold)``: forces after
  the relaxation.
"""

import contextlib as _contextlib
from pathlib import Path as _Path

import numpy as _np

__all__ = [
    "visualize_interaction_curves",
    "visualize_relaxed_forces",
    "visualize_wrapped_model_outputs",
]

_STYLE = _Path(__file__).resolve().parents[3] / "shared" / "alchemi-figure.mplstyle"
_GREEN, _GREY, _LIGHT_GREY = "#76B900", "#6F6F6F", "#B8B8B8"
# "Below the threshold" means strictly below, as in the step check (helpers.agent05._THRESHOLD_WORD).
_THRESHOLD_WORD = "below"

_VIEW_WORDS = {
    "table_heads": ("", "value", "unit"),
    "table_outputs": "wrapper outputs",
    "table_device": "device",
    "table_energy": "energy",
    "table_forces": "forces",
    "forces_heads": ("molecule", "atoms", "largest force [eV/Å]", "threshold [eV/Å]", f"{_THRESHOLD_WORD} the threshold"),
    "forces_line": (
        "largest force per molecule [eV/Å]: {values}; threshold {threshold} eV/Å; "
        "{below} of {n} below the threshold"
    ),
    "table_line": "wrapper outputs: {outputs}; energy {energy} eV; forces {forces} eV/Å; device {device}",
    "yes": "yes",
    "no": "no",
    "curves_ylabel": "Interaction energy [kcal/mol]",
    "curves_xlabel": "Intermolecular coordinate",
    "curves_names": {"composed": "AIMNet2 + Coulomb + D3", "wrapped": "AceFF 2.0 (wrapped)"},
    "curves_line": (
        "{first}, against {second}, over the {n} scan points: RMSE {value:.2f} kcal/mol"
    ),
    "curves_colour": {"wrapped": "green", "other": "grey"},
}


def _show_table(rows, heads) -> None:
    import pandas as pd
    from IPython.display import display

    display(pd.DataFrame(rows, columns=list(heads)).style.hide(axis="index"))


@_contextlib.contextmanager
def _course_style():
    """The course figure style (Open Sans, 920 px wide) for everything drawn inside; yields pyplot."""

    import matplotlib.pyplot as plt

    from ..common import register_course_fonts

    register_course_fonts()  # before the style names the course font
    with plt.style.context(str(_STYLE)):
        yield plt


def _show(figure, alt: str) -> None:
    """Show a figure drawn in the course figure style as one 920 px picture."""

    from base64 import b64encode
    from html import escape
    from io import BytesIO

    import matplotlib.pyplot as plt
    from IPython.display import HTML, display

    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)
    payload = b64encode(buffer.getvalue()).decode("ascii")
    display(
        HTML(
            f'<img src="data:image/png;base64,{payload}" alt="{escape(alt, quote=True)}" '
            'style="display:block;box-sizing:border-box;width:100%;max-width:920px;height:auto;margin:0">'
        )
    )


def visualize_wrapped_model_outputs(aceff_model) -> None:
    """Show what the wrapped model returns on the 90 pair-scan structures.

    Takes ``aceff_model`` (the wrapped model of the Example); it builds its own batch of the
    structures. Shows a table of the outputs, the device and the shapes and units of energy and
    forces, then prints the same as one line:

    wrapper outputs: energy, forces; energy (90, 1) eV; forces (1140, 3) eV/Å; device cuda:0
    """

    out = aceff_model(_core._scan_batch(_core._pair_scan_data()[0]))
    outputs = ", ".join(sorted(aceff_model.model_config.active_outputs))
    device = str(next(aceff_model.parameters()).device)
    rows = [
        (_VIEW_WORDS["table_outputs"], outputs, ""),
        (_VIEW_WORDS["table_device"], device, ""),
        (_VIEW_WORDS["table_energy"], str(_core._shape(out["energy"])), "eV"),
        (_VIEW_WORDS["table_forces"], str(_core._shape(out["forces"])), "eV/Å"),
    ]
    _show_table(rows, _VIEW_WORDS["table_heads"])
    print(
        _VIEW_WORDS["table_line"].format(
            outputs=outputs, energy=_core._shape(out["energy"]), forces=_core._shape(out["forces"]), device=device
        )
    )


def visualize_interaction_curves(scan_labels, **energies) -> None:
    """Plot the interaction energy E(AB) - E(A) - E(B) in kcal/mol of each pair scan, one curve
    per model, one panel per pair.

    Takes ``scan_labels`` (from ``helpers.load_pair_scans()``) and each model's (90, 1) energy
    tensor in eV as a keyword: ``composed=composed_energy``, ``wrapped=aceff_energy``. The wrapped
    model is the green curve and the others are grey. Under the figure it prints one line per
    pair of models, the wrapped model first: each curve by name and colour, and the RMSE of their
    interaction energies over the scan points, in kcal/mol, for example

    AceFF 2.0 (wrapped), green, against AIMNet2 + Coulomb + D3, grey, over the 30 scan points: RMSE 1.74 kcal/mol
    """

    colors = {"wrapped": _GREEN}
    curves = {key: _core._interaction(value, scan_labels) for key, value in energies.items()}
    scale = _np.array([lab["scale"] for lab in scan_labels])
    systems = tuple(dict.fromkeys(lab["system_name"] for lab in scan_labels))
    system_of = _np.array([lab["system_name"] for lab in scan_labels])
    with _course_style() as plt:
        figure, axes = plt.subplots(1, len(systems), figsize=(9.2, 4.0), sharex=True, squeeze=False)
        for axis, system in zip(axes.ravel(), systems):
            mask = system_of == system
            order = _np.argsort(scale[mask])
            for key, values in curves.items():
                axis.plot(
                    scale[mask][order],
                    values[mask][order],
                    color=colors.get(key, _GREY),
                    linewidth=2.4 if key in colors else 2.0,
                    label=_VIEW_WORDS["curves_names"].get(key, key),
                    zorder=4 if key in colors else 3,
                )
            axis.axhline(0.0, color=_LIGHT_GREY, linewidth=0.8)
            axis.set_title(system)
        axes[0, 0].set_ylabel(_VIEW_WORDS["curves_ylabel"])
        figure.supxlabel(_VIEW_WORDS["curves_xlabel"], color=plt.rcParams["axes.labelcolor"])
        handles, labels = axes[0, -1].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside upper center", ncol=len(labels))
        _show(
            figure,
            "Interaction curves of the wrapped and the composed model across three dissociation scans.",
        )
    keys = sorted(curves, key=lambda key: key != "wrapped")  # the wrapped model first

    def name(key):
        colour = _VIEW_WORDS["curves_colour"].get(key, _VIEW_WORDS["curves_colour"]["other"])
        return f"{_VIEW_WORDS['curves_names'].get(key, key)}, {colour}"

    for i, first in enumerate(keys):
        for second in keys[i + 1 :]:
            value = float(_np.sqrt(_np.mean((curves[first] - curves[second]) ** 2)))
            print(_VIEW_WORDS["curves_line"].format(first=name(first), second=name(second), n=len(scan_labels), value=value))


def visualize_relaxed_forces(relaxed_batch, relaxed_max_force, force_threshold) -> None:
    """Show each molecule's largest force after the relaxation beside the threshold.

    Takes ``relaxed_batch`` (the relaxed Batch), ``relaxed_max_force`` (one value per molecule,
    in eV/Å) and ``force_threshold`` (eV/Å). Shows a table, one row per molecule, then prints the
    same as one line, for example

    largest force per molecule [eV/Å]: ethanol 0.0496, ...; threshold 0.05 eV/Å; 5 of 5 below the threshold
    """

    import torch

    force = torch.as_tensor(relaxed_max_force).detach().cpu().double().flatten()
    if len(force) != relaxed_batch.num_graphs:
        raise ValueError(
            f"relaxed_max_force should hold one value per molecule ({relaxed_batch.num_graphs}); "
            f"found {len(force)}. Run the step check."
        )
    threshold = float(force_threshold)
    sizes = relaxed_batch.num_nodes_per_graph.detach().cpu().long().tolist()
    rows = [
        (name, size, _core._force_text(value, threshold), f"{threshold:g}", _VIEW_WORDS["yes"] if _core._below(value, threshold) else _VIEW_WORDS["no"])
        for name, size, value in zip(_core._molecule_names(relaxed_batch), sizes, force.tolist())
    ]
    _show_table(rows, _VIEW_WORDS["forces_heads"])
    below = sum(_core._below(value, threshold) for value in force.tolist())
    print(
        _VIEW_WORDS["forces_line"].format(
            values=", ".join(f"{row[0]} {row[2]}" for row in rows),
            threshold=f"{threshold:g}",
            below=below,
            n=len(rows),
        )
    )


# The lesson's data and shared numbers live in helpers.agent05; imported last, so either module can
# be imported first.
from .. import agent05 as _core  # noqa: E402
