# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helper interface used by Agent 02, Many molecules, one batch."""

from __future__ import annotations

import warnings
from pathlib import Path

from ase import Atoms

from . import agent02_text as T
from .common import configure_tutorial as _configure_tutorial
from .visualize.agent02 import (  # noqa: F401  the results helpers, re-exported for the notebook
    visualize_batch_rows,
    visualize_build_routes,
    visualize_energy_and_forces,
    visualize_fields,
    visualize_store,
)

__all__ = [
    "MOLECULES",
    "configure_tutorial",
    "load_molecule",
    "load_phenacetin",
    "load_rattled_molecules",
    "make_work_dir",
    "show_session",
    "visualize_batch_rows",
    "visualize_build_routes",
    "visualize_energy_and_forces",
    "visualize_fields",
    "visualize_store",
]

_QUIET = False  # True while a step check runs: the check's own loader calls print nothing

WORK_DIR = Path(__file__).resolve().parents[1] / "agent02_work"
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "agent02"  # saved, verified default structures

# name -> SMILES; the five molecules of the lesson, 147 atoms in total
MOLECULES = {
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "capsaicin": "COc1cc(CNC(=O)CCCC/C=C/C(C)C)ccc1O",
}
_SEED = 7  # fixed embedding seed: the same geometry on every machine


def configure_tutorial(*args, **kwargs):
    """Course display defaults; also quiets two library warnings that the model-call and store cells would print.

    Both are harmless here: Toolkit reads a float64 energy back as float32 (the store table and its last line compare
    at that precision), and AIMNet2's wrapper reads a scalar from a tensor that still tracks gradients.
    """

    result = _configure_tutorial(*args, **kwargs)
    try:  # importing the AIMNet2 wrapper puts a "show every UserWarning once" rule in front of all others; import it first
        import nvalchemi.models.aimnet2  # noqa: F401
    except Exception:  # the filters below still hold for everything that does not import it
        pass
    warnings.filterwarnings("ignore", message=r"AtomicData field .* was cast from", category=UserWarning)
    warnings.filterwarnings("ignore", message=r"Converting a tensor with requires_grad=True to a scalar", category=UserWarning)
    return result


def make_work_dir() -> Path:
    """Create and return the folder where the agent writes its files."""

    WORK_DIR.mkdir(exist_ok=True)
    return WORK_DIR


make_work_dir()


AGENT_GUIDE = Path(__file__).resolve().parents[1] / "AGENT-GUIDE.md"


def _in_kernel() -> bool:
    """True inside a notebook kernel (a Jupyter or nbclient run); False in a script."""

    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and getattr(shell, "kernel", None) is not None


def show_session() -> None:
    """Show the agent guide (``notebooks/AGENT-GUIDE.md``) once, then print the three lines of this lesson.

    Inside a notebook kernel the guide is shown rendered (Markdown display only); in a script it is printed as text.
    """

    guide = AGENT_GUIDE.read_text()
    if _in_kernel():
        from IPython.display import Markdown, display

        display(Markdown(guide))
    else:
        print(guide.rstrip("\n") + "\n")
    print(T.SESSION)


def load_molecule(name: str) -> Atoms:
    """Return one of the five lesson molecules as an ASE ``Atoms`` object.

    Prints one line, for example
    ``load_molecule: caffeine, 24 atoms, built with RDKit from its SMILES string``
    (aspirin 21, ibuprofen 33, paracetamol 20, capsaicin 49 atoms).
    """

    atoms = _build_molecule(name)
    _say(T.LOAD_MOLECULE_LINE.format(name=name, atoms=len(atoms)))
    return atoms


def _build_molecule(name: str) -> Atoms:
    """One lesson molecule from its SMILES string, without the printed line."""

    from rdkit import Chem
    from rdkit.Chem import AllChem

    if name not in MOLECULES:
        raise ValueError(f"Unknown molecule {name!r}; expected one of {', '.join(MOLECULES)}")
    mol = Chem.AddHs(Chem.MolFromSmiles(MOLECULES[name]))
    if AllChem.EmbedMolecule(mol, randomSeed=_SEED) != 0:
        raise RuntimeError(f"Could not build a 3D structure for {name}")
    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    atoms = Atoms(
        [atom.GetSymbol() for atom in mol.GetAtoms()],
        positions=mol.GetConformer().GetPositions(),
        pbc=False,
    )
    atoms.info["name"] = name
    return atoms


def _say(text: str) -> None:
    """Print a loader's line, except inside a step check."""

    if not _QUIET:
        print(text)


def _read_saved(name: str) -> Atoms:
    from ase.io import read

    atoms = read(DATA_DIR / f"{name}.xyz")
    atoms.info["name"] = name
    return atoms


def load_phenacetin() -> Atoms:
    """Return the default molecule of "Try it: add a molecule of your own" as an ASE ``Atoms`` object.

    Prints ``load_phenacetin: phenacetin, 26 atoms, built with RDKit from its SMILES string``.
    """

    atoms = _read_saved("phenacetin")
    _say(T.LOAD_PHENACETIN_LINE.format(atoms=len(atoms)))
    return atoms


def load_rattled_molecules(n_structures: int = T.PROVISIONAL_N_STRUCTURES) -> list[Atoms]:
    """Return ``n_structures`` ASE structures: the five lesson molecules in turn, each copy rattled.

    Prints one line; for 1,000 structures
    ``load_rattled_molecules: 1,000 structures, the five lesson molecules in turn, 20 to 49 atoms each, 29,400 atoms in all,
    built with RDKit; every copy rattled by 0.02 Å``.
    """

    import numpy as np

    if n_structures < 1:
        raise ValueError("n_structures must be at least 1")
    base = [_build_molecule(name) for name in MOLECULES]
    rng = np.random.default_rng(_SEED)
    structures = []
    for i in range(n_structures):
        atoms = base[i % len(base)].copy()
        atoms.positions += rng.normal(scale=0.02, size=atoms.positions.shape)  # 0.02 A: copies differ
        atoms.info["name"] = base[i % len(base)].info["name"]
        structures.append(atoms)
    sizes = [len(a) for a in structures]
    _say(T.LOAD_RATTLED_LINE.format(structures=len(structures), smallest=min(sizes), largest=max(sizes), atoms=sum(sizes)))
    return structures


if __name__ == "__main__":
    import sys

    from .agent02_checks import run_check

    if len(sys.argv) == 3 and sys.argv[1] == "check":
        raise SystemExit(run_check(sys.argv[2]))
    print("usage: python -m helpers.agent02 check <step>")
    raise SystemExit(2)
