# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Result helper of Agent 01, Meet your agent. Re-exported from ``helpers.agent01``."""

from __future__ import annotations

import warnings
from typing import Any

__all__ = ["visualize_molecule"]


def visualize_molecule(my_molecule: Any) -> None:
    """Show one molecule as a rotatable 3D view and print one line about it.

    Takes ``my_molecule``: one structure, ASE ``Atoms`` or Toolkit ``AtomicData``.
    Prints ``<formula>: <n> atoms``, for example ``C8H10N4O2: 24 atoms``.
    The view is drawn by the shared course viewer (``helpers.viewers`` and
    ``helpers.viewers_three``, with ``shared/alchemi-viewer/``); this helper
    holds no drawing code of its own.
    """

    from IPython.display import display

    from .. import viewers_three
    from ..agent01 import as_atoms

    atoms = as_atoms(my_molecule)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # IPython suggests IFrame for the viewer's srcdoc
        display(viewers_three.show_structure_three(atoms))
    print(f"{atoms.get_chemical_formula()}: {len(atoms)} atoms")
