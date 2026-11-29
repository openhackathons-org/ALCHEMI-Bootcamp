# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Result helpers of Agent 04, Made to order: each shows one result and prints its numbers in one line.

The notebook calls them as ``helpers.visualize_<...>(...)`` after
``from helpers import agent04 as helpers``. The figures and tables are drawn
by ``helpers.agent04_plots``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .. import agent04_plots as _plots

__all__ = [
    "visualize_conformers",
    "visualize_interaction_curves",
    "visualize_ncia_accuracy",
    "visualize_single_molecule_check",
]


def visualize_interaction_curves(scan_labels: Sequence[Mapping[str, Any]], **energies: Any) -> None:
    """Plot the interaction energy E(AB) - E(A) - E(B) along the three pair scans, one line per model.

    Takes ``scan_labels`` from ``helpers.load_nci_scans()`` and one or more
    energies as keywords: ``base=base_energy``, ``composed=composed_energy``,
    ``no_d3=no_d3_energy`` (each (90, 1) or (90,), in eV, in the loader's order).
    The CCSD(T)/CBS references are drawn as open circles. With ``base`` and
    ``no_d3`` the plot also shows the bare MLIP with D3, which this helper
    computes with Toolkit's D3 term.

    Prints one line: each model's mean absolute error against the reference in
    kcal/mol, over the 30 scan points and, in brackets, per pair.
    """

    data = _plots.interaction_curves_data(scan_labels, **energies)
    _plots._show(lambda: _plots.build_interaction_figure(data), _plots.ALT_TEXTS["curves"])
    print(_plots.curves_summary(data))


def visualize_ncia_accuracy(ncia_energy: Any) -> None:
    """Plot predicted against CCSD(T)/CBS interaction energy for the 205 NCIA pairs.

    Takes ``ncia_energy``, shape (615, 1) in eV, AB, A, B per pair in the order of
    ``helpers.load_ncia()``; the references are ``helpers.load_ncia_references()``.

    Prints one line: the mean absolute error of ``ncia_energy`` in kcal/mol, beside
    that of the bare AIMNet2, which the helper computes.
    """

    data = _plots.ncia_accuracy_data(ncia_energy)
    _plots._show(lambda: _plots.build_ncia_figure(data), _plots.ALT_TEXTS["ncia"])
    bare = _plots.mae(_plots.interaction_kcal(_plots.bare_ncia_energy()), data["reference"])
    print(_plots.SUMMARY_LINES["ncia"].format(n=len(data["reference"]), mae=data["mae"], bare=bare))


def visualize_single_molecule_check(aimnet_model: Any, composed_model: Any) -> None:
    """Show a table for ethanol: the largest force on an atom with four models, and O-H after relaxing.

    Takes ``aimnet_model`` (the bare AIMNet2) and ``composed_model``; builds the
    D3-only and electrostatics-only variants from them with Toolkit pieces.

    Prints one line: the four largest forces in eV/Å and the two O-H lengths in Å.
    """

    data = _plots.single_molecule_check_data(aimnet_model, composed_model)
    _plots._show(lambda: _plots.build_single_molecule_table(data), _plots.ALT_TEXTS["ethanol"])
    print(_plots.ethanol_summary(data))


def visualize_conformers(
    conformer_batch: Any,
    relaxed_conformers: Any,
    conformer_energy: Any,
    basin_rule: Mapping[str, Any] | Callable[[np.ndarray], int] | None = None,
) -> None:
    """Show the Ramachandran map of the conformer search and a viewer of the lowest-energy conformer.

    Takes ``conformer_batch`` (the starts), ``relaxed_conformers`` (the same
    conformers after relaxing, same order) and ``conformer_energy`` ((n,) or
    (n, 1), in eV, same order). Grey open circles are the starts, green dots the
    relaxed end points, open diamonds published minima. ``basin_rule`` sets how
    end points are counted as basins; see ``agent04_plots.count_basins``.

    Prints one line: the energy of the highest relaxed conformer above the lowest,
    in kcal/mol.
    """

    from IPython.display import display

    from ..viewers_three import show_molecule_three

    data = _plots.conformers_data(conformer_batch, relaxed_conformers, conformer_energy, basin_rule)
    _plots._show(lambda: _plots.build_conformers_figure(data), _plots.ALT_TEXTS["conformers"])
    display(show_molecule_three(data["lowest_atoms"]))
    print(_plots.conformers_summary(data))
    if _plots.SHOW_RANKING:
        _plots._show(lambda: _plots.build_ranking_table(data), _plots.ALT_TEXTS["ranking"])
