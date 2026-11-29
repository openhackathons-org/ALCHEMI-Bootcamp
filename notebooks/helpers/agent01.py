# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helper interface used by Agent 01, Meet your agent.

The notebook's setup cell calls ``configure_tutorial()``, ``make_work_dir()`` and
``show_session()``; the results cell calls ``visualize_molecule()`` (from
``helpers/visualize/agent01.py``); the step's own code prints the energy.
``load_caffeine()`` returns the saved default for "Your first prompt"
(caffeine, ``data/agent01/caffeine.xyz``). The step check
is ``python -m helpers.agent01 check <step>``, run from ``notebooks/``; its
contract and messages are in ``agent01_check``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ase import Atoms

from .common import configure_tutorial as _configure_course
from .visualize.agent01 import visualize_molecule

__all__ = [
    "as_atoms",
    "as_energy",
    "configure_tutorial",
    "load_caffeine",
    "make_work_dir",
    "show_session",
    "visualize_molecule",
]

WORK_DIR = Path(__file__).resolve().parents[1] / "agent01_work"
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "agent01"
GUIDE = Path(__file__).resolve().parents[1] / "AGENT-GUIDE.md"
SESSION_LINES = (
    "notebook    notebooks/alchemi-agent-01-meet-your-agent.ipynb",
    "helpers     from helpers import agent01 as helpers",
    "work in     notebooks/agent01_work/",
)
DEFAULT_MOLECULE = "caffeine"
DEFAULT_ENERGY_EV = -18517.4883  # AIMNet2Wrapper as Toolkit ships it, on the saved caffeine (data/agent01/validated-results.md)


def make_work_dir() -> Path:
    """Create and return the folder where the agent writes its files."""

    WORK_DIR.mkdir(exist_ok=True)
    return WORK_DIR


make_work_dir()  # the folder exists as soon as the helpers are imported, before the setup cell runs


def configure_tutorial() -> None:
    """Apply the course display defaults and silence known library notices."""

    # The AIMNet2 wrapper registers its own warning filter when imported, so the
    # import comes first and the course filters are applied on top of it.
    import nvalchemi.models.aimnet2  # noqa: F401

    _configure_course()


def _in_kernel() -> bool:
    """True inside a Jupyter kernel, where a Markdown display renders."""

    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and getattr(shell, "kernel", None) is not None


def show_session() -> None:
    """Show the agent guide (``notebooks/AGENT-GUIDE.md``) once, then print this lesson's three lines.

    Inside a notebook kernel the guide is a rendered Markdown display; in a
    script it is printed as plain text.
    """

    guide = GUIDE.read_text()
    if _in_kernel():
        from IPython.display import Markdown, display

        display(Markdown(guide))
    else:
        print(guide.rstrip("\n"))
        print()
    print("\n".join(SESSION_LINES))


LOADER_LINES = (
    "caffeine: one molecule, 24 atoms (C8H10N4O2), built with RDKit from its SMILES string",
    'note for your agent: the molecule is neutral; its total charge is in atoms.info["charge"]',
)


def load_caffeine() -> Atoms:
    """The default molecule for "Your first prompt", as ASE ``Atoms``.

    caffeine: one molecule, 24 atoms (C8H10N4O2), built with RDKit from its SMILES string
    note for your agent: the molecule is neutral; its total charge is in atoms.info["charge"]
    """

    atoms = _read_caffeine()
    print("\n".join(LOADER_LINES))
    return atoms


def _read_caffeine() -> Atoms:
    """The saved caffeine, read without printing; the step check uses this call."""

    from ase.io import read

    atoms = read(DATA_DIR / f"{DEFAULT_MOLECULE}.xyz", format="xyz")  # plain xyz: the comment line is not parsed
    atoms.info["name"] = DEFAULT_MOLECULE
    atoms.info["charge"] = 0
    return atoms


def as_atoms(molecule: Any) -> Atoms:
    """Return an ASE structure from ``Atoms`` or from one Toolkit ``AtomicData``."""

    if isinstance(molecule, Atoms):
        return molecule
    from .viewers import _data_to_atoms

    return _data_to_atoms(molecule)


def as_energy(value: Any) -> float:
    """Return one Python float from a float, a NumPy value or a one-element tensor."""

    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "reshape"):
        value = value.reshape(-1)[0]
    return float(value)


if __name__ == "__main__":
    import sys

    from .agent01_check import run_check

    if len(sys.argv) == 3 and sys.argv[1] == "check":
        raise SystemExit(run_check(sys.argv[2]))
    print("usage: python -m helpers.agent01 check <step>")
    raise SystemExit(2)
