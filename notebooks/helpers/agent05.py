# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helper interface used by Agent 05, Guest model.

Defaults for the "Try it" pieces: ``load_pair_scans()`` (the structures of the molecule pairs of
Made to order and the composed model's energies on them) and ``load_small_molecules()`` (five
small molecules within the 30-atom range of AceFF 2.0). Each loader returns structures and prints
what it holds; the agent builds the batch. The result helpers live in
``helpers/visualize/agent05.py`` and are re-exported here: ``visualize_wrapped_model_outputs``,
``visualize_interaction_curves``, ``visualize_relaxed_forces``. Step check (the course's own
tool): ``python -m helpers.agent05 check <step>``.

The fixed lines of the check are in ``_WORDS``; the lines that name what a step file left are
written where they are found, in the ``_*_problems`` functions.
"""

from __future__ import annotations

import contextlib
import logging
import traceback
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from ase import Atoms

from .common import configure_tutorial as _configure_tutorial
from .visualize.agent05 import (  # the result helpers, re-exported: helpers.visualize_<...>(...)
    visualize_interaction_curves,
    visualize_relaxed_forces,
    visualize_wrapped_model_outputs,
)

__all__ = [
    "configure_tutorial",
    "load_aspirin",
    "load_malonaldehyde",
    "load_pair_scans",
    "load_small_molecules",
    "make_work_dir",
    "show_session",
    "visualize_interaction_curves",
    "visualize_relaxed_forces",
    "visualize_wrapped_model_outputs",
]

_NOTEBOOKS = Path(__file__).resolve().parents[1]
WORK_DIR = _NOTEBOOKS / "agent05_work"
_DATA = _NOTEBOOKS / "data" / "agent05"
_COMPOSED_SCANS = _DATA / "pair_scans_composed.npz"  # composed AIMNet2 + Coulomb + D3 energies, eV
_MOLECULES = _DATA / "molecules.extxyz"  # five small molecules, each within 30 atoms
_KCAL_PER_EV = 23.060548  # 1 eV in kcal/mol

# "Below the threshold" means strictly below: a value equal to the threshold, or above it by any
# amount, is not below. The forces view (helpers/visualize/agent05.py) and the line of the check
# use this word.
_THRESHOLD_WORD = "below"
_TRAINED_ATOMS = 30  # largest molecules in AceFF 2.0's training data (model card)

# The words of the views and the fixed lines of the check, in one place.
_WORDS = {
    "check_ok": "OK",
    "check_problems": "{n} problem(s)",
    "check_usage": "usage: python -m helpers.agent05 check <step>   steps: {steps}",
    "check_unknown": "unknown step {step!r}; steps: {steps}",
    "check_nofile": "{file} not found in {folder}",
    "check_failed": "{file} failed: fix the error above and run the check again",
    "script_name": "{step}: {file} uses {name}, which does not exist in a notebook cell; remove that line",
    "unexpected": "unexpected: {text} (the step still passes)",
    "above_threshold": (
        "every molecule's largest force should be " + _THRESHOLD_WORD + " force_threshold ({limit:g} eV/Å); "
        "not below it: {names}"
    ),
    "note_size": (
        "note: {names} larger than the {limit} atoms of AceFF 2.0's training molecules, so the model is "
        "untested at that size (the step still passes)"
    ),
    "left_out": "relaxed_batch holds {n} molecules and {name} holds {m}, so {k} did not reach relaxed_batch",
}


class _HubTokenNotice(logging.Filter):
    """Drop the Hub's "You are sending unauthenticated requests to the HF Hub" line, a WARNING record.

    The Hub sends it with the first download of a session that has no HF_TOKEN; ``huggingface_hub``
    logs it on the logger ``huggingface_hub.utils._http``. The AceFF download is public and needs
    no token.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return not (
            record.levelno == logging.WARNING
            and "You are sending unauthenticated requests to the HF Hub" in record.getMessage()
        )


def configure_tutorial() -> None:
    """Apply the course style (light only) and quiet two library notices of the AceFF load.

    TorchMD-Net warns "Old-format checkpoint detected" when it loads the AceFF checkpoint and remaps it
    itself; the filter is narrow, by message and module. The course setup imports
    Toolkit's models first, so this filter sits in front of the "once" rule they add.
    The Hub's token notice is dropped by message on its one logger (see ``_HubTokenNotice``).
    """

    _configure_tutorial()
    warnings.filterwarnings(
        "ignore",
        message=r"Old-format checkpoint detected",
        category=UserWarning,
        module=r"torchmdnet\.models\.model",
    )
    hub_logger = logging.getLogger("huggingface_hub.utils._http")
    if not any(isinstance(rule, _HubTokenNotice) for rule in hub_logger.filters):
        hub_logger.addFilter(_HubTokenNotice())


def make_work_dir() -> Path:
    """Create and return the folder where the agent writes its files."""

    WORK_DIR.mkdir(exist_ok=True)
    return WORK_DIR


make_work_dir()


_AGENT_GUIDE = _NOTEBOOKS / "AGENT-GUIDE.md"
_LESSON_LINES = (
    "notebook    notebooks/alchemi-agent-05-guest-model.ipynb\n"
    "helpers     from helpers import agent05 as helpers\n"
    "work in     notebooks/agent05_work/"
)


def _in_kernel() -> bool:
    """True inside a notebook kernel (IPython with a kernel attached)."""

    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and getattr(shell, "kernel", None) is not None


def show_session() -> None:
    """Show what the learner gives their agent at the start of the session: the agent guide
    ``notebooks/AGENT-GUIDE.md`` once (rendered in a notebook kernel; as plain text in a script
    or the step check), then print the three lines of this lesson (notebook, helpers, work in)."""

    guide = _AGENT_GUIDE.read_text(encoding="utf-8")
    if _in_kernel():
        from IPython.display import Markdown, display

        display(Markdown(guide))
    else:
        print(guide.rstrip("\n"))
        print()
    print(_LESSON_LINES)


_SMALL_MOLECULE_NOTES = (
    'note for your agent: acetate has a total charge of -1; each molecule\'s charge is in atoms.info["charge"]',
    f"note for your agent: AceFF 2.0 was trained on molecules of up to {_TRAINED_ATOMS} atoms",
)
_PAIR_SCAN_NOTES = (
    'note for your agent: the total charge of each structure is in atoms.info["charge"] ({charges}); '
    "keep it when you build the batch",
    "note for your agent: keep the loader's order; scan_labels and composed_energy follow it",
)


def _size_range(structures) -> str:
    sizes = [len(a) for a in structures]
    return f"{min(sizes)} to {max(sizes)} atoms"


def load_small_molecules() -> list[Atoms]:
    """Return five small molecules as ASE ``Atoms``: ethanol, acetate (charge -1), aspirin,
    paracetamol and caffeine, 7 to 24 atoms, built with RDKit from SMILES strings (see
    ``data/agent05/README.md``). Each carries its name and total charge in ``info``.

    Prints one line on what it holds, then the facts the agent cannot know on its own:

    note for your agent: acetate has a total charge of -1; each molecule's charge is in atoms.info["charge"]
    note for your agent: AceFF 2.0 was trained on molecules of up to 30 atoms
    """

    from ase.io import read

    molecules = list(read(_MOLECULES, index=":"))
    names = [m.info["name"] for m in molecules]
    print(
        f"load_small_molecules: {', '.join(names[:-1])} and {names[-1]}; "
        f"{len(molecules)} molecules of {_size_range(molecules)}; built with RDKit from SMILES strings"
    )
    for line in _SMALL_MOLECULE_NOTES:
        print(line)
    return molecules


def _pair_scan_data():
    """The pair-scan structures, labels and composed energies, without printing."""

    import torch

    from .nci import load_nci_atlas

    atoms, rows, refs = load_nci_atlas()
    labels = []
    for r in refs.itertuples(index=False):
        sel = rows[(rows["system_id"] == r.system_id) & (rows["scale"] == r.scale)]
        idx = {f: int(sel[sel["fragment"] == f]["graph_index"].iloc[0]) for f in ("AB", "A", "B")}
        labels.append(
            {
                "system_id": str(r.system_id),
                "system_name": str(r.system_name),
                "interaction_class": str(r.interaction_class),
                "scale": float(r.scale),
                "idx_ab": idx["AB"],
                "idx_a": idx["A"],
                "idx_b": idx["B"],
                "ref_ccsd_t_cbs": float(r.ccsd_t_cbs_kcal_mol),
                "ref_dft_d3": float(r.dft_d3_kcal_mol),
            }
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    composed_energy = torch.tensor(np.load(_COMPOSED_SCANS)["composed_energy"], device=device)
    if len(atoms) != 90 or len(labels) != 30 or tuple(composed_energy.shape) != (90, 1):
        raise RuntimeError("pair-scan data does not match the stored composed energies")
    return atoms, labels, composed_energy


def _scan_batch(structures):
    """One Batch of the pair-scan structures, in their order, total charges kept (for the views and
    the check; the learner's agent builds its own)."""

    import torch
    from nvalchemi.data import AtomicData, Batch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return Batch.from_data_list([AtomicData.from_atoms(a, device=device) for a in structures]).to(device)


def load_pair_scans():
    """Return ``(scan_structures, scan_labels, composed_energy)`` for the pair scans.

    scan_structures: list of 90 ASE ``Atoms`` in file order (AB, A, B for each of 30 scan points),
    each with its total charge in ``info["charge"]``. scan_labels: 30 dicts, one per scan point,
    with the structure indices and the reference interaction energies in kcal/mol.
    composed_energy: (90, 1) tensor in eV from the composed AIMNet2 + Coulomb + D3 model of the
    previous notebook, in the same order as scan_structures.

    Prints one line on what it holds, then the facts the agent cannot know on its own:

    note for your agent: the total charge of each structure is in atoms.info["charge"] (0 or -1); keep it when you build the batch
    note for your agent: keep the loader's order; scan_labels and composed_energy follow it
    """

    atoms, labels, composed_energy = _pair_scan_data()
    charges = sorted({int(a.info["charge"]) for a in atoms}, reverse=True)
    print(
        'load_pair_scans: the three molecular pairs of "Made to order" at ten separations, each point '
        f"as AB, A and B; {len(atoms)} structures of {_size_range(atoms)}; NCI Atlas (J. Řezáč and "
        "contributors, CC BY 4.0); with the composed model's energies on them"
    )
    print(_PAIR_SCAN_NOTES[0].format(charges=" or ".join(str(c) for c in charges)))
    print(_PAIR_SCAN_NOTES[1])
    return atoms, labels, composed_energy


# --------------------------------------------------------------------------
# Numbers shared by the result helpers (helpers/visualize/agent05.py) and the step check
# --------------------------------------------------------------------------
def _shape(value):
    """The shape of a tensor or array as a tuple; None for a value without a shape."""

    shape = getattr(value, "shape", None)
    return tuple(shape) if shape is not None else None


def _below(value: float, limit: float) -> bool:
    """True when a largest force is strictly below the threshold, with no allowance (the view and
    the check share this one comparison)."""

    return bool(float(value) < float(limit))


def _force_text(value: float, limit: float) -> str:
    """The value with at least four decimals, and more until the printed number reads on the same
    side of the threshold as the value itself (0.04997 shows as 0.04997, not 0.0500)."""

    value, limit = float(value), float(limit)
    if value == limit:
        return f"{value:.4f}"
    for decimals in range(4, 13):
        text = f"{value:.{decimals}f}"
        if float(text) != limit and (float(text) < limit) == (value < limit):
            return text
    return repr(value)


def _formula(batch) -> list[str]:
    """One Hill formula per graph of a Batch, from its atomic numbers."""

    from ase.data import chemical_symbols

    numbers = batch.atomic_numbers.detach().cpu().long().numpy()
    owner = batch.batch_idx.detach().cpu().long().numpy()
    names = []
    for graph in range(batch.num_graphs):
        counts = Counter(chemical_symbols[z] for z in numbers[owner == graph])
        order = [s for s in ("C", "H") if s in counts] + sorted(s for s in counts if s not in ("C", "H"))
        names.append("".join(s + (str(counts[s]) if counts[s] > 1 else "") for s in order))
    return names


def _molecule_names(batch) -> list[str]:
    """One name per graph: the molecule's name when its formula is one of the default molecules
    (as the hint and the loader name them), otherwise its Hill formula."""

    from ase.io import read

    known = {m.get_chemical_formula(mode="hill"): m.info["name"] for m in read(_MOLECULES, index=":")}
    return [known.get(formula, formula) for formula in _formula(batch)]


def _interaction(energy, scan_labels) -> np.ndarray:
    """E(AB) - E(A) - E(B) in kcal/mol for each scan point, from a (90, 1) energy tensor in eV."""

    import torch

    e = torch.as_tensor(energy).detach().cpu().double().flatten().numpy() * _KCAL_PER_EV
    ab, a, b = (np.array([lab[k] for lab in scan_labels]) for k in ("idx_ab", "idx_a", "idx_b"))
    return e[ab] - e[a] - e[b]


# --------------------------------------------------------------------------
# Kept for a later notebook: the loaders, views and checks of three pieces that are not steps of
# this notebook (a timestep scan, a proton hop, a two-name check of the wrapped model). No cell
# calls them and `check <step>` does not list them; the tests keep them working:
# `load_aspirin`, `load_malonaldehyde`, `_parked_problems`; their views are in `helpers/_agent05_parked.py`.
# --------------------------------------------------------------------------
_SEED = 7  # fixed embedding seed: the same geometry on every machine


def _embed(smiles: str, name: str, charge: int = 0) -> Atoms:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=_SEED) != 0:
        raise RuntimeError(f"Could not build a 3D structure for {name}")
    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    atoms = Atoms(
        [atom.GetSymbol() for atom in mol.GetAtoms()],
        positions=mol.GetConformer().GetPositions(),
        pbc=False,
    )
    atoms.info["name"] = name
    atoms.info["charge"] = charge  # AceFF takes the total charge of each structure
    return atoms


def load_aspirin() -> Atoms:
    """Return aspirin (21 atoms, total charge 0) as an ASE ``Atoms`` object."""

    return _embed("CC(=O)Oc1ccccc1C(=O)O", "aspirin")


def load_malonaldehyde() -> Atoms:
    """Return enol malonaldehyde, O=CH-CH=CH-OH, with its O-H...O hydrogen bond.

    ``info["hop_pair"]`` holds the indices of the transferring hydrogen and the far oxygen.
    """

    from rdkit import Chem
    from rdkit.Chem import AllChem

    for seed in range(_SEED, _SEED + 200):
        mol = Chem.AddHs(Chem.MolFromSmiles(r"O=C/C=C\O"))  # atoms 0 O(carbonyl) ... 4 O(hydroxyl)
        if AllChem.EmbedMolecule(mol, randomSeed=seed) != 0:
            continue
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        pos = mol.GetConformer().GetPositions()
        hydroxyl_h = next(a.GetIdx() for a in mol.GetAtomWithIdx(4).GetNeighbors() if a.GetAtomicNum() == 1)
        if np.linalg.norm(pos[hydroxyl_h] - pos[0]) < 2.3:  # hydrogen bond to the far oxygen
            atoms = Atoms([a.GetSymbol() for a in mol.GetAtoms()], positions=pos, pbc=False)
            atoms.info.update(name="malonaldehyde", charge=0, hop_pair=(int(hydroxyl_h), 0))
            return atoms
    raise RuntimeError("Could not build a hydrogen-bonded malonaldehyde")


_PARKED_STEPS = {
    "aceff_check": "aceff_check.py",
    "timestep_scan": "timestep_scan.py",
    "proton_hop": "proton_hop.py",
}


def _parked_problems(step: str, ns: dict) -> list[str]:
    """One plain line per problem for one of the three kept steps."""

    import torch

    found: list[str] = []

    def need(name):
        if name not in ns:
            found.append(f"{name} is missing: the file must create it")
            return None
        return ns[name]

    def finite(name, value):
        if not bool(torch.isfinite(torch.as_tensor(value).float()).all()):
            found.append(f"{name} has values that are not finite")

    if step == "aceff_check":
        energy, force = need("aceff_energy"), need("aceff_max_force")
        if energy is not None:
            if _shape(energy) != (90, 1):
                found.append(f"aceff_energy has shape {_shape(energy)}, expected (90, 1)")
            finite("aceff_energy", energy)
        if force is not None:
            value = torch.as_tensor(force).float()
            if value.numel() != 1:
                found.append("aceff_max_force must be one number")
            elif not 0.0 <= float(value) < 50.0:
                found.append(f"aceff_max_force is {float(value):.3g} eV/Å, outside the range of a force")
    elif step == "timestep_scan":
        dt, saved, energy = need("replica_dt"), need("saved_step"), need("total_energy")
        if dt is not None and saved is not None and energy is not None:
            n_replicas, n_saved = len(torch.as_tensor(dt).flatten()), len(torch.as_tensor(saved).flatten())
            if n_replicas < 2 or len(set(torch.as_tensor(dt).flatten().tolist())) != n_replicas:
                found.append("replica_dt must hold two or more different timesteps, in fs")
            if _shape(energy) != (n_saved, n_replicas):
                found.append(f"total_energy has shape {_shape(energy)}, expected (n_saved, n_replicas) = ({n_saved}, {n_replicas})")
    elif step == "proton_hop":
        distance, grid, free, store = need("hop_distance"), need("cv_grid"), need("free_energy"), need("hop_store")
        if distance is not None:
            if len(_shape(distance) or ()) != 2 or _shape(distance)[1] < 2:
                found.append("hop_distance must have shape (n_saved, n_walkers) with several walkers")
            elif not (0.5 < float(torch.as_tensor(distance).min()) and float(torch.as_tensor(distance).max()) < 6.0):
                found.append("hop_distance is outside the range of an O-H distance, in Å")
        if grid is not None and free is not None and _shape(grid) != _shape(free):
            found.append("cv_grid and free_energy must have the same shape (n_bins,)")
        if store is not None and distance is not None and len(store) != _shape(distance)[0]:
            found.append("hop_store must hold one frame for each saved step of one walker")
    return found


# --------------------------------------------------------------------------
# The step check: python -m helpers.agent05 check <step>
#
# The check runs the setup cell, the files of the earlier steps, then the step's file, all in one
# namespace as the notebook does after %load. Then it checks exactly what the step promises and
# prints one plain line per problem. A result off the expected relation is reported as
# "unexpected" and passes. Exit code 0 passes, 1 fails.
# --------------------------------------------------------------------------
_STEPS = {
    "aceff_wrapper": {"file": "aceff_wrapper.py", "after": []},
    "aceff_pairs": {"file": "aceff_pairs.py", "after": ["aceff_wrapper"]},
    "aceff_relax": {"file": "aceff_relax.py", "after": ["aceff_wrapper"]},
}
# Names a script has and a notebook cell does not; the check runs a file without them, as %load does.
_SCRIPT_NAMES = {"__file__"}
_PAIR_RELATION_LIMIT = 5.0  # kcal/mol: mean |wrapped - composed| interaction energy on the scans


def _unexpected_pairs(energy, ns) -> list[str]:
    """Lines for a wrapped-model curve that departs from the composed model's curve by a lot."""

    import torch

    labels, composed = ns.get("scan_labels"), ns.get("composed_energy")
    if labels is None or composed is None or _shape(energy) != _shape(composed):
        return []
    if not bool(torch.isfinite(torch.as_tensor(energy)).all()):
        return []
    gap = float(np.mean(np.abs(_interaction(energy, labels) - _interaction(composed, labels))))
    if gap <= _PAIR_RELATION_LIMIT:
        return []
    return [
        _WORDS["unexpected"].format(
            text=(
                f"the interaction energies of aceff_energy differ from the composed model's by "
                f"{gap:.1f} kcal/mol on average, so the unit may not be eV"
            )
        )
    ]


def _largest_start(ns: dict, relaxed) -> tuple[str | None, int]:
    """Name and size of the largest set of molecules the step's file made: a Batch, or a list of
    ASE Atoms or AtomicData. Only names the step's own file created count (``_step_names``, set
    by ``_check``); without that record every name but the pair scans counts."""

    from nvalchemi.data import AtomicData, Batch

    names = ns.get("_step_names")
    best: tuple[str | None, int] = (None, 0)
    for name, value in ns.items():
        if name.startswith("_") or name in ("scan_batch", "scan_structures") or value is relaxed:
            continue
        if names is not None and name not in names:
            continue
        if isinstance(value, Batch):
            count = int(value.num_graphs)
        elif isinstance(value, (list, tuple)) and value and all(isinstance(v, (Atoms, AtomicData)) for v in value):
            count = len(value)
        else:
            continue
        if count > best[1]:
            best = (name, count)
    return best


def _need(step: str, name: str, ns: dict, problems: list[str]):
    """The value of a name the step file should have created; None, with a line, when it is missing."""

    if name not in ns:
        problems.append(f"{step}: {name} is missing; the step file should create it")
        return None
    return ns[name]


def _finite(step: str, name: str, value, problems: list[str]) -> None:
    import torch

    if not bool(torch.isfinite(torch.as_tensor(value).double()).all()):
        problems.append(f"{step}: {name} should be finite everywhere; found values that are not (nan or inf)")


def _wrapper_problems(step: str, ns: dict, problems: list[str], notes: list[str]) -> None:
    """aceff_model returns energy and forces of the right shapes on a batch of the pair-scan
    structures (built by the check), on the GPU when there is one."""

    import torch

    model = _need(step, "aceff_model", ns, problems)
    if model is None:
        return
    config = getattr(model, "model_config", None)
    if config is None or not {"energy", "forces"} <= set(config.active_outputs):
        problems.append(f"{step}: aceff_model should return energy and forces; its outputs are different")
        return
    if torch.cuda.is_available() and next(model.parameters()).device.type != "cuda":
        problems.append(f"{step}: aceff_model should be on the gpu; found {next(model.parameters()).device}")
        return
    batch = _scan_batch(ns["scan_structures"])
    out = model(batch)
    n = batch.num_graphs
    if _shape(out["energy"]) != (n, 1):
        problems.append(
            f"{step}: the energy of aceff_model on the {n} pair-scan structures should have shape "
            f"({n}, 1); found {_shape(out['energy'])}"
        )
    if _shape(out["forces"]) != (batch.num_nodes, 3):
        problems.append(
            f"{step}: the forces of aceff_model should have shape (n_atoms, 3) = "
            f"({batch.num_nodes}, 3); found {_shape(out['forces'])}"
        )
    _finite(step, "the energy of aceff_model", out["energy"], problems)
    notes += _unexpected_pairs(out["energy"].detach(), ns)


def _batch_problems(step: str, batch, structures, problems: list[str]) -> None:
    """scan_batch holds the structures of scan_structures, in the loader's order, charges kept."""

    import torch
    from nvalchemi.data import Batch

    if not isinstance(batch, Batch):
        problems.append(f"{step}: scan_batch should be a Batch of the structures of scan_structures; found {type(batch).__name__}")
        return
    if structures is None:
        return
    n = len(structures)
    if batch.num_graphs != n:
        problems.append(f"{step}: scan_batch should hold the {n} structures of scan_structures; found {batch.num_graphs}")
        return
    sizes = batch.num_nodes_per_graph.detach().cpu().long().tolist()
    numbers = batch.atomic_numbers.detach().cpu().long().tolist()
    want_numbers = [int(z) for a in structures for z in a.get_atomic_numbers()]
    if sizes != [len(a) for a in structures] or numbers != want_numbers:
        problems.append(
            f"{step}: scan_batch should keep the order of scan_structures (scan_labels and "
            "composed_energy follow it); its structures are in another order"
        )
        return
    charge = getattr(batch, "charge", None)
    have = None if charge is None else torch.as_tensor(charge).detach().cpu().double().reshape(-1)
    want = torch.tensor([float(a.info["charge"]) for a in structures], dtype=torch.float64)
    if have is None or have.shape != want.shape or not bool(torch.equal(have, want)):
        problems.append(
            f'{step}: scan_batch should keep the total charge of each structure (atoms.info["charge"]); '
            "its charges differ"
        )


def _pairs_problems(step: str, ns: dict, problems: list[str], notes: list[str]) -> None:
    """scan_batch holds scan_structures in order with their charges; aceff_energy has one finite
    row for each structure."""

    batch = _need(step, "scan_batch", ns, problems)
    if batch is not None:
        _batch_problems(step, batch, ns.get("scan_structures"), problems)
    energy = _need(step, "aceff_energy", ns, problems)
    if energy is None:
        return
    want = _shape(ns.get("composed_energy"))
    if _shape(energy) != want:
        problems.append(
            f"{step}: aceff_energy should have shape {want} in eV (one row for each structure of "
            f"scan_batch); found {_shape(energy)}"
        )
        return
    _finite(step, "aceff_energy", energy, problems)
    notes += _unexpected_pairs(energy, ns)


def _relax_problems(step: str, ns: dict, problems: list[str], notes: list[str]) -> None:
    """Every molecule of relaxed_batch has its largest force below force_threshold, and
    relaxed_max_force holds those forces."""

    import torch

    batch, force, threshold = [
        _need(step, name, ns, problems) for name in ("relaxed_batch", "relaxed_max_force", "force_threshold")
    ]
    if batch is None or force is None or threshold is None:
        return
    n = getattr(batch, "num_graphs", None)
    f = torch.as_tensor(force).detach().cpu().double()
    if n is None:
        problems.append(f"{step}: relaxed_batch should be a Batch of molecules; found {type(batch).__name__}")
        return
    if tuple(f.shape) != (n,):
        problems.append(
            f"{step}: relaxed_max_force should have one value for each molecule, shape ({n},) in "
            f"eV/Å; found shape {tuple(f.shape)}"
        )
        return
    if torch.as_tensor(threshold).numel() != 1 or not float(threshold) > 0:
        problems.append(f"{step}: force_threshold should be one number above 0, in eV/Å")
        return
    limit = float(threshold)
    _finite(step, "relaxed_max_force", f, problems)
    names = _molecule_names(batch)
    above = [f"{name} ({_force_text(v, limit)})" for name, v in zip(names, f.tolist()) if not _below(v, limit)]
    if above:
        problems.append(f"{step}: " + _WORDS["above_threshold"].format(limit=limit, names=", ".join(above)))
    model = ns.get("aceff_model")
    if model is not None:
        off = (_largest_forces(model, batch).cpu().double() - f).abs().max().item()
        if off > 1e-3:
            problems.append(
                f"{step}: relaxed_max_force should be the largest force on an atom of each molecule "
                f"after the relaxation; a fresh call of aceff_model gives values up to {off:.4f} eV/Å away"
            )
    sizes = batch.num_nodes_per_graph.detach().cpu().long().tolist()
    large = [f"{name} ({size} atoms)" for name, size in zip(names, sizes) if size > _TRAINED_ATOMS]
    if large:
        verb = " is" if len(large) == 1 else " are"
        notes.append(_WORDS["note_size"].format(names=", ".join(large) + verb, limit=_TRAINED_ATOMS))
    start, count = _largest_start(ns, batch)
    if count > n:
        text = _WORDS["left_out"].format(n=n, name=start, m=count, k=count - n)
        notes.append(_WORDS["unexpected"].format(text=text))


def _largest_forces(model, batch):
    """The largest force on an atom of each molecule, from a fresh call of the model on a copy."""

    import torch

    fresh = model(batch.clone())["forces"].detach().norm(dim=-1)
    per = torch.zeros(batch.num_graphs, device=fresh.device, dtype=fresh.dtype)
    return per.scatter_reduce(0, batch.batch_idx.long(), fresh, reduce="amax", include_self=False)


_STEP_PROBLEMS = {
    "aceff_wrapper": _wrapper_problems,
    "aceff_pairs": _pairs_problems,
    "aceff_relax": _relax_problems,
}


def _problems(step: str, ns: dict) -> tuple[list[str], list[str]]:
    """Return (problems, notes): one plain line per problem, and the lines that still pass."""

    problems: list[str] = []
    notes: list[str] = []
    _STEP_PROBLEMS[step](step, ns, problems, notes)
    return problems, notes


def _check(step: str) -> int:
    """Run the setup cell, the earlier files and the step's file; print the verdict. Returns the exit code."""

    if step not in _STEPS:
        print(_WORDS["check_unknown"].format(step=step, steps=", ".join(_STEPS)))
        return 2
    ns: dict = {"__name__": "__main__"}
    with contextlib.redirect_stdout(None):  # the loader's lines are for the notebook, not the check
        exec(
            "from helpers import agent05 as helpers\n"
            "helpers.configure_tutorial()\n"
            "work_dir = helpers.make_work_dir()\n"
            "scan_structures, scan_labels, composed_energy = helpers.load_pair_scans()\n",
            ns,
        )
    for name in [*_STEPS[step]["after"], step]:
        path = WORK_DIR / _STEPS[name]["file"]
        if not path.exists():
            print(_WORDS["check_nofile"].format(file=path.name, folder=WORK_DIR))
            return 1
        before = set(ns)
        try:
            exec(compile(path.read_text(), str(path), "exec"), ns)
        except Exception as error:
            if isinstance(error, NameError) and getattr(error, "name", None) in _SCRIPT_NAMES:
                print("problem:", _WORDS["script_name"].format(step=step, file=path.name, name=error.name))
                print(_WORDS["check_problems"].format(n=1))
            else:
                traceback.print_exc()
                print(_WORDS["check_failed"].format(file=path.name))
            return 1
    ns["_step_names"] = set(ns) - before  # the names the step's own file created
    found, notes = _problems(step, ns)
    for line in found:
        print("problem:", line)
    for line in notes:
        print(line)
    print(_WORDS["check_ok"] if not found else _WORDS["check_problems"].format(n=len(found)))
    return 0 if not found else 1


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "check":
        raise SystemExit(_check(sys.argv[2]))
    print(_WORDS["check_usage"].format(steps=", ".join(_STEPS)))
    raise SystemExit(2)
