# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helper interface used by Agent 08, Paths of least resistance, batched.

The model and the three reactions of the notebook live here. The result helpers
(``visualize_*``) are in ``helpers.visualize.agent08`` and re-exported here; the
figures and tables they draw are in ``agent08_views``; the step contracts and the step check
(``python -m helpers.agent08 check <step>``, run from ``notebooks/``) are in
``agent08_check``.
"""

from __future__ import annotations

import contextlib
import functools
import io
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from ase import Atoms

from .agent08_views import show_reactions
from .common import configure_tutorial as _configure_tutorial
from .visualize.agent08 import (
    visualize_energy_profiles,
    visualize_neb_log,
    visualize_paths,
    visualize_saddle_table,
    visualize_vacancy_hop,
)

__all__ = [
    "REACTIONS",
    "RELAX_FMAX",
    "configure_tutorial",
    "largest_forces",
    "load_model",
    "load_copper_vacancy_hop",
    "load_neb_settings",
    "load_reactions",
    "make_work_dir",
    "save_copper_vacancy_hop",
    "save_default_reactions",
    "show_reactions",
    "show_session",
    "visualize_energy_profiles",
    "visualize_neb_log",
    "visualize_paths",
    "visualize_saddle_table",
    "visualize_vacancy_hop",
]

# The folder of the step files. ALCHEMI_AGENT08_WORK names another folder.
WORK_DIR = Path(os.environ.get("ALCHEMI_AGENT08_WORK") or Path(__file__).resolve().parents[1] / "agent08_work")
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "agent08"
# The saved default ends, two frames per reaction, relaxed with the notebook's model (AIMNet2 + Coulomb).
REACTIONS_FILE = DATA_DIR / "reactions-v2.extxyz"
# The two ends of the copper vacancy hop, relaxed at fixed cell with MACE-MPA-0 (section 4 of the notebook).
COPPER_HOP_FILE = DATA_DIR / "copper-vacancy-hop.extxyz"
NOTEBOOK = "notebooks/alchemi-agent-08-paths-of-least-resistance.ipynb"
AGENT_GUIDE = Path(__file__).resolve().parents[1] / "AGENT-GUIDE.md"  # what an agent is told, written for the whole course
# The notebook's model is AIMNet2 with its Coulomb term: Toolkit's
# model.compute_hessian works on it.
MODEL_NAME = "aimnet2-wb97m-d3_0"
COULOMB_CUTOFF = 15.0  # Å
MODEL_LINE = "model: AIMNet2 with its Coulomb term"  # what load_model prints
# Largest per-atom force norm, in eV/Å, that the loader accepts on the two ends of a path. It is
# six times below the NEB stop of neb_settings (0.003) and ten times below the saddle tolerance of
# the step check (0.005), so an end reads as a stationary point in every later test.
RELAX_FMAX = 0.0005
SAVE_FMAX = 0.0002  # eV/Å, the saved ends are relaxed to this, so that they pass RELAX_FMAX on any machine
RELAX_MAX_STEPS = 3000

# Lines this module can print or raise to the learner.
MESSAGES = {
    "ends_not_relaxed": (
        "the two ends of the paths did not relax: the largest force on an atom is {force:.4f} eV/Å "
        "after {steps} steps, and the loader asks for {fmax:g} eV/Å"
    ),
    "unknown_reaction": "Unknown reaction {name!r}; expected one of {known}",
}

# The lines load_reactions prints: what it loads, then the facts the agent cannot know on its own.
LOADER_LINES = (
    "reactions: {count} reactions of {smallest} to {largest} atoms ({names}), a relaxed reactant and "
    "product for each; built for this course with ASE, no outside data",
    "note for your agent: atoms are in the same order at both ends and the two ends already lie over "
    "each other; do not align them again",
    "note for your agent: the HNC end stays turned by 60 degrees so that the H moves around the C-N bond; "
    "keep it that way",
)


# MACE prints this line at every model load (section 4); lesson 03 drops it the same way.
_MACE_DEFAULT_LINE = "Using medium MPA-0 model as default MACE-MP model"


def _quiet_mace_default_line() -> None:
    """Drop MACE's "Using medium MPA-0 model as default" line; every other line passes through.

    The mechanism of lesson 03 (``helpers.agent03``): ``MACEWrapper.from_checkpoint``
    calls ``mace.calculators.foundations_models.download_mace_mp_checkpoint`` at each
    load, and that function prints the line. It is a print, not a warning, so the
    function is wrapped once, in its own module, and the wrapper drops the line by
    its text. The first import of mace runs under the course guard, which drops
    torch's "``torch.jit.script`` is deprecated" notice and shows every other warning.
    """

    try:
        from .model_support import suppress_known_mace_load_noise

        with suppress_known_mace_load_noise():
            from mace.calculators import foundations_models
    except Exception:  # without MACE there is no line to drop
        return
    original = foundations_models.download_mace_mp_checkpoint
    if getattr(original, "_alchemi_quiet", False):
        return

    @functools.wraps(original)
    def quiet(*args, **kwargs):
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                return original(*args, **kwargs)
        finally:
            kept = [line for line in buffer.getvalue().splitlines(keepends=True) if not line.startswith(_MACE_DEFAULT_LINE)]
            sys.stdout.write("".join(kept))

    quiet._alchemi_quiet = True
    foundations_models.download_mace_mp_checkpoint = quiet


def configure_tutorial() -> None:
    """Apply the course style and, as in lesson 03, drop MACE's default-model line and two library notices.

    MACE also warns "To copy construct from a tensor ..." each time a model is
    converted to cuEquivariance; that notice does not describe the learner's run.
    """

    _configure_tutorial()
    _quiet_mace_default_line()
    warnings.filterwarnings(
        "ignore",
        message=r"To copy construct from a tensor.*",
        category=UserWarning,
        module=r"mace\.modules\.models",
    )


def make_work_dir() -> Path:
    """Create and return the folder where the agent writes its files."""

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    return WORK_DIR


def show_session() -> None:
    """Show what the learner gives their agent at the start of the session.

    The course's agent guide, ``notebooks/AGENT-GUIDE.md``, once: rendered as
    Markdown inside a notebook kernel, printed as plain text when no IPython
    kernel is running (a script or the step check). Then, in both cases, three
    printed lines for this lesson: the notebook, the helpers import and the
    work folder.
    """

    guide = AGENT_GUIDE.read_text(encoding="utf-8")
    try:
        from IPython import get_ipython
        from IPython.display import Markdown, display
    except ImportError:
        get_ipython = None
    if get_ipython is not None and get_ipython() is not None:
        display(Markdown(guide))  # in a notebook kernel: the guide rendered, once
    else:
        print(guide.rstrip("\n") + "\n")  # a script or the step check: the guide as plain text
    print(
        f"  notebook    {NOTEBOOK}\n"
        "  helpers     from helpers import agent08 as helpers\n"
        "  work in     notebooks/agent08_work/"
    )


# ---------------------------------------------------------------------------
# Model: AIMNet2 with its Coulomb term
# ---------------------------------------------------------------------------


def _coulomb_adapter(cutoff: float):
    """The course Coulomb term, in a form that also gives second derivatives.

    The course adapter in ``model_support`` computes its energy in plain
    PyTorch, so it can be differentiated twice; it only lacks the declaration
    that Toolkit's ``compute_hessian`` asks for. The subclass adds it.
    """

    from .model_support import DirectCoulombAdapter

    class TwiceDifferentiableCoulomb(DirectCoulombAdapter):
        """Finite Coulomb term for isolated molecules, fed by AIMNet2's partial charges."""

        def _validate_derivative_request(self, request) -> None:
            """Accept second derivatives."""

    return TwiceDifferentiableCoulomb(cutoff=cutoff)


def load_model(device):
    """Return the model of the notebook, ready for energies and forces.

    AIMNet2 with its Coulomb term, as composed in "Made to order". One
    autograd group: AIMNet2 hands its partial charges to the Coulomb
    term (cutoff 15 Å), and the forces come from the summed energy. Energies
    in eV, forces in eV/Å. ``model.compute_hessian`` works on this model.

    Prints one line: ``model: AIMNet2 with its Coulomb term``.
    """

    import logging

    # Loading AIMNet2 sets the root logger to INFO, so later INFO lines of other libraries (MACE in
    # section 4) would print in the notebook. The level goes back to what it was; handlers stay.
    root = logging.getLogger()
    level = root.level

    import torch
    from nvalchemi.models import (
        AIMNet2Wrapper,
        PipelineGroup,
        PipelineModelWrapper,
        PipelineStep,
    )

    device = torch.device(device)
    aimnet = AIMNet2Wrapper.from_checkpoint(MODEL_NAME, device=device).eval()
    coulomb = _coulomb_adapter(COULOMB_CUTOFF).to(device).eval()
    groups = [
        PipelineGroup(
            steps=[PipelineStep(aimnet, wire={"charges": "partial_charges"}), coulomb],
            use_autograd=True,
        )
    ]
    model = PipelineModelWrapper(groups=groups, neighbor_adaptation="always").to(device).eval()
    aimnet.set_config("active_outputs", {"energy", "forces", "charges"})
    coulomb.set_config("active_outputs", {"energy", "forces"})
    model.set_config("active_outputs", {"energy", "forces", "charges"})
    root.setLevel(level)
    print(MODEL_LINE)
    return model


# ---------------------------------------------------------------------------
# Reactions: two ends per path, atoms matched by index
# ---------------------------------------------------------------------------


def _rotate_about(points, origin, axis, degrees):
    """Turn ``points`` by ``degrees`` about the line through ``origin`` along ``axis``."""

    axis = axis / np.linalg.norm(axis)
    t = np.deg2rad(degrees)
    v = points - origin
    return origin + (
        v * np.cos(t) + np.cross(axis, v) * np.sin(t) + np.outer(v @ axis, axis) * (1 - np.cos(t))
    )


def _ammonia():
    """NH3 and its mirror image: the N goes through the H3 plane, H indices kept."""

    from ase.build import molecule

    a = molecule("NH3")
    b = a.copy()
    p = b.positions.copy()
    hs = p[1:]
    normal = np.cross(hs[1] - hs[0], hs[2] - hs[0])
    normal /= np.linalg.norm(normal)
    p[0] = p[0] - 2.0 * ((p[0] - hs.mean(0)) @ normal) * normal
    b.positions = p
    return a, b


def _ethane():
    """Staggered ethane and the next staggered minimum: the turn is split between the methyls."""

    from ase.build import molecule

    a = molecule("C2H6")
    b = a.copy()
    p = b.positions.copy()
    axis = p[1] - p[0]
    p[2:5] = _rotate_about(p[2:5], p[0], axis, -60.0)
    p[5:8] = _rotate_about(p[5:8], p[1], axis, +60.0)
    b.positions = p
    return a, b


def _hcn():
    """HCN and HNC. The C-N axis is turned by 60 degrees between the ends, so the H moves
    around the bond; a straight line between collinear ends would pass through it."""

    a = Atoms("HCN", positions=[[-1.07, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]])
    b = Atoms("HCN", positions=[[2.17, 0.0, 0.0], [0.0, 0.0, 0.0], [1.17, 0.0, 0.0]])
    mid = np.array([0.58, 0.0, 0.0])
    b.positions = _rotate_about(b.positions, mid, np.array([0.0, 0.0, 1.0]), 60.0)
    return a, b


def _malonaldehyde():
    """The chelated enol of malonaldehyde and the same molecule after the proton moved.

    Atoms: O1 C1 C2 C3 O2 H(C1) H(C2) H(C3) H(O). The other end is the same
    shape mirrored through the plane x = 0, with the partner atoms exchanged.
    """

    pos = np.array(
        [
            [-1.28, -1.20, 0.0],  # O1 carbonyl
            [-1.22, 0.03, 0.0],  # C1
            [0.00, 0.76, 0.0],  # C2
            [1.19, 0.11, 0.0],  # C3
            [1.29, -1.21, 0.0],  # O2 hydroxyl
            [-2.17, 0.60, 0.0],  # H on C1
            [0.00, 1.84, 0.0],  # H on C2
            [2.13, 0.66, 0.0],  # H on C3
            [0.37, -1.57, 0.0],  # H on O2
        ]
    )
    a = Atoms("OCCCOHHHH", positions=pos)
    partner = [4, 3, 2, 1, 0, 7, 6, 5, 8]
    b = a.copy()
    b.positions = pos[partner] * np.array([-1.0, 1.0, 1.0])
    return a, b


def _corannulene():
    """Corannulene, C20H10, as a bowl and as the same bowl inverted: z -> -z, every atom keeps its index.

    Hand-written C5v coordinates: a hub pentagon of five C, one spoke C outward
    from each, and between two spokes a pair of rim CH. The flat layout is bent
    into a paraboloid (z = -0.07 r^2 Å) so that relaxing it finds the bowl and
    not the flat molecule, which is the saddle point of the inversion.
    """

    symbols, points = [], []
    for k in range(5):  # hub ring
        t = np.deg2rad(72.0 * k)
        symbols.append("C")
        points.append((1.20 * np.cos(t), 1.20 * np.sin(t)))
    for k in range(5):  # spokes, one per hub atom
        t = np.deg2rad(72.0 * k)
        symbols.append("C")
        points.append((2.58 * np.cos(t), 2.58 * np.sin(t)))
    for k in range(5):  # rim CH pairs between spokes k and k + 1
        for side in (-12.0, 12.0):
            t = np.deg2rad(72.0 * k + 36.0 + side)
            symbols.append("C")
            points.append((3.45 * np.cos(t), 3.45 * np.sin(t)))
    for k in range(5):
        for side in (-12.0, 12.0):
            t = np.deg2rad(72.0 * k + 36.0 + side)
            symbols.append("H")
            points.append((4.53 * np.cos(t), 4.53 * np.sin(t)))
    flat = np.array(points)
    radius2 = (flat ** 2).sum(axis=1)
    bowl = np.column_stack([flat, -0.07 * radius2])
    bowl -= bowl.mean(axis=0)
    a = Atoms(symbols, positions=bowl)
    b = Atoms(symbols, positions=bowl * np.array([1.0, 1.0, -1.0]))
    return a, b


# name -> builder of the two unrelaxed ends, atoms matched by index
REACTIONS = {
    "ammonia inversion": _ammonia,
    "ethane rotation": _ethane,
    "corannulene bowl inversion": _corannulene,
    "HCN to HNC": _hcn,
    "malonaldehyde proton transfer": _malonaldehyde,
}
_KEEPS_ITS_TURN = ("HCN to HNC",)  # the product keeps the orientation its builder gave it
# The lesson's default set (educator, 29 Nov 2026): HCN to HNC and ethane rotation are out of it, their builders
# and saved frames stay; corannulene bowl inversion is in.
DEFAULT_REACTIONS = (
    "ammonia inversion",
    "corannulene bowl inversion",
    "malonaldehyde proton transfer",
)


def largest_forces(model, atoms_list) -> list[float]:
    """Largest per-atom force norm on every structure, in eV/Å, from a fresh model call."""

    from nvalchemi.data import AtomicData, Batch

    from .model_support import prepare_model_batch

    device = next(model.parameters()).device
    batch = Batch.from_data_list([AtomicData.from_atoms(a, device=device) for a in atoms_list], device=device)
    forces = model(prepare_model_batch(batch, model))["forces"].detach().cpu().numpy().astype(float)
    counts = [len(a) for a in atoms_list]
    return [float(np.linalg.norm(f, axis=1).max()) for f in np.split(forces, np.cumsum(counts)[:-1])]


def _relax(model, atoms_list, fmax: float = RELAX_FMAX, max_steps: int = RELAX_MAX_STEPS):
    """Relax every structure in one batch with L-BFGS; return ASE ``Atoms`` in the same order.

    The result is measured with a fresh model call. A structure that is still
    above ``fmax`` after ``max_steps`` raises: an end that is not a minimum
    would spoil every later test of a path.
    """

    import torch
    from nvalchemi.data import AtomicData, Batch
    from nvalchemi.dynamics import LBFGS, ConvergenceHook, FusedStage

    device = next(model.parameters()).device
    records = []
    for atoms in atoms_list:
        data = AtomicData.from_atoms(atoms, device=device)
        data.add_system_property(
            "energy", torch.zeros((1, 1), dtype=data.positions.dtype, device=device)
        )
        data.add_node_property("forces", torch.zeros_like(data.positions))
        records.append(data)
    batch = Batch.from_data_list(records, device=device)
    engine = LBFGS(
        model=model, n_steps=max_steps, convergence_hook=ConvergenceHook.from_fmax(fmax)
    )
    stage = FusedStage(sub_stages=[(0, engine)], device_type=device.type)
    for hook in model.make_neighbor_hooks():
        stage.register_hook(hook)
    with stage:
        batch = stage.run(batch, n_steps=max_steps + 10)
    counts = batch.num_nodes_per_graph.tolist()
    relaxed = []
    for atoms, positions in zip(atoms_list, torch.split(batch.positions.detach().cpu(), counts)):
        new = atoms.copy()
        new.positions = positions.numpy()
        relaxed.append(new)
    worst = max(largest_forces(model, relaxed))
    if not worst <= fmax:
        raise RuntimeError(MESSAGES["ends_not_relaxed"].format(force=worst, fmax=fmax, steps=max_steps))
    return relaxed


def _lay_over(p, q):
    """Return ``p`` turned and moved onto ``q`` (same atom order, proper rotation)."""

    pc, qc = p - p.mean(0), q - q.mean(0)
    u, _, vt = np.linalg.svd(pc.T @ qc)
    d = np.sign(np.linalg.det(u @ vt))
    return pc @ (u @ np.diag([1.0, 1.0, d]) @ vt) + q.mean(0)


def _bare(atoms) -> Atoms:
    """A copy with the symbols and positions only, without what the file added."""

    return Atoms(atoms.get_chemical_symbols(), positions=atoms.positions.copy())


def _lay_product_over(name: str, reactant, product) -> None:
    """Lay the product of reaction ``name`` over its reactant, unless it keeps the turn of its builder."""

    if name not in _KEEPS_ITS_TURN:
        product.positions = _lay_over(product.positions, reactant.positions)


def _saved_ends(names: list[str]):
    """The saved default ends of ``names`` as ``(reactants, products)``, or None when a frame is missing."""

    from ase.io import read

    if not REACTIONS_FILE.is_file():
        return None
    frames = {(a.info.get("reaction"), a.info.get("end")): a for a in read(REACTIONS_FILE, index=":")}
    if any((name, end) not in frames for name in names for end in ("reactant", "product")):
        return None
    return [_bare(frames[(n, "reactant")]) for n in names], [_bare(frames[(n, "product")]) for n in names]


def _built_ends(names: list[str]):
    """The unrelaxed ends of ``names`` from the builders in ``REACTIONS``."""

    pairs = [REACTIONS[name]() for name in names]
    return [a for a, _ in pairs], [b for _, b in pairs]


def load_reactions(model, names=None):
    """Return ``(reactants, products, reaction_names)``.

    ``reactants[i]`` and ``products[i]`` are the two ends of path ``i`` as ASE
    ``Atoms``: minima of ``model`` with a largest force at or below
    0.0005 eV/Å, with atoms matched by index and the two ends
    already laid over each other, so a straight line between them is a fair
    first path. Do not align them again.

    It prints what it loads and a note for the agent:

    reactions: 3 reactions of 4 to 30 atoms (ammonia inversion, corannulene
    bowl inversion, malonaldehyde proton transfer), a relaxed reactant and
    product for each; built for this course with ASE, no outside data

    note for your agent: atoms are in the same order at both ends and the two
    ends already lie over each other; do not align them again

    With ``names`` that include "HCN to HNC" it adds the note that the HNC end
    stays turned by 60 degrees.

    The ends are read from the saved default file ``data/agent08/reactions-v2.extxyz``
    and measured with ``model``. Where a force is above the limit (another
    model, for example), the ends are relaxed again with
    ``model``; the loader raises when they do not get there.

    ``names`` picks reactions from ``REACTIONS``; the default is ``DEFAULT_REACTIONS``, three of them.
    """

    names = list(names or DEFAULT_REACTIONS)
    unknown = [name for name in names if name not in REACTIONS]
    if unknown:
        raise ValueError(MESSAGES["unknown_reaction"].format(name=unknown[0], known=", ".join(REACTIONS)))
    ends = _saved_ends(names) or _built_ends(names)
    reactants, products = ends
    if max(largest_forces(model, reactants + products)) > RELAX_FMAX:
        relaxed = _relax(model, reactants + products)
        reactants, products = relaxed[: len(names)], relaxed[len(names) :]
    for name, a, b in zip(names, reactants, products):
        _lay_product_over(name, a, b)
        a.info["name"] = b.info["name"] = name
    sizes = [len(a) for a in reactants]
    print(LOADER_LINES[0].format(count=len(names), smallest=min(sizes), largest=max(sizes), names=", ".join(names)))
    if "HCN to HNC" in names:
        print("\n".join(LOADER_LINES[1:]))
    else:
        print(LOADER_LINES[1])
    return reactants, products, names


NEB_SETTINGS = dict(num_images=8, fmax=0.003, regular_fmax=0.03, n_steps=600)
NEB_SETTINGS_LINE = (
    "neb_settings: num_images 8 (both ends included), fmax 0.003 eV/Å, regular_fmax 0.03 eV/Å, n_steps 600"
)


def load_neb_settings() -> dict:
    """Return ``neb_settings``, the NEB settings of the lesson, as a dict.

    ``num_images`` is the number of images per path, both ends included;
    ``fmax`` (eV/Å, largest per-atom force norm) is where a path stops;
    ``regular_fmax`` (eV/Å) is where the climbing image starts; ``n_steps`` is
    the step budget of the whole run. A new dict at every call.

    It prints one line:

    neb_settings: num_images 8 (both ends included), fmax 0.003 eV/Å,
    regular_fmax 0.03 eV/Å, n_steps 600
    """

    print(NEB_SETTINGS_LINE)
    return dict(NEB_SETTINGS)


def save_default_reactions(model, path: Path | None = None, names=None) -> Path:
    """Build reactions of ``REACTIONS`` with ASE, relax the ends with ``model`` and save them.

    This is how ``data/agent08/reactions-v2.extxyz`` was made: the builders in
    ``REACTIONS`` (ASE only), relaxed to 0.0002 eV/Å, the product laid over
    the reactant. Each frame carries ``reaction`` and ``end`` in its comment
    line. ``names`` builds only those reactions and keeps the saved frames of
    the others as they are (corannulene bowl inversion was added this way on
    29 Nov 2026); the default builds all. Frames are written in the order of
    ``REACTIONS``. Returns the path written.
    """

    from ase.io import read, write

    names = list(names or REACTIONS)
    path = Path(path or REACTIONS_FILE)
    reactants, products = _built_ends(names)
    relaxed = _relax(model, reactants + products, fmax=SAVE_FMAX)
    new = {}
    for k, name in enumerate(names):
        a, b = relaxed[k], relaxed[len(names) + k]
        _lay_product_over(name, a, b)
        for atoms, end in ((a, "reactant"), (b, "product")):
            atoms.info = {"reaction": name, "end": end}
            new[(name, end)] = atoms
    old = {}
    if path.is_file():
        old = {(a.info.get("reaction"), a.info.get("end")): a for a in read(path, index=":")}
    frames = []
    for name in REACTIONS:
        for end in ("reactant", "product"):
            frame = new.get((name, end), old.get((name, end)))
            if frame is not None:
                frames.append(frame)
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, frames, format="extxyz")
    return path


# ---------------------------------------------------------------------------
# A barrier in a material: one vacancy hop in fcc copper
# ---------------------------------------------------------------------------

COPPER_REPEAT = 3  # the 3x3x3 conventional cell: 108 sites, 107 atoms with the vacancy
COPPER_LOADER_LINES = (
    "copper vacancy hop: fcc copper, 107 atoms, one vacancy; the two ends of one hop, built for this course with ASE",
    "note for your agent: the cell is periodic and stays fixed along the path",
    "note for your agent: atoms are in the same order at both ends",
)


def copper_lattice_constant(model, low: float = 3.55, high: float = 3.70, count: int = 31) -> dict:
    """The fcc lattice constant of copper for ``model``, in Å, from an energy scan of the perfect cell.

    The 3x3x3 conventional cell (108 atoms) is scaled to ``count`` lattice
    constants between ``low`` and ``high``; all are evaluated in one batch.
    A parabola fitted to the seven points around the lowest energy gives the
    minimum. Returns ``{"a": ..., "scan_a": [...], "scan_energy_per_atom": [...]}``.
    """

    from ase.build import bulk
    from nvalchemi.data import AtomicData, Batch

    from .model_support import prepare_model_batch

    device = next(model.parameters()).device
    values = np.linspace(low, high, count)
    cells = [bulk("Cu", "fcc", a=float(a), cubic=True).repeat((COPPER_REPEAT,) * 3) for a in values]
    batch = Batch.from_data_list([AtomicData.from_atoms(c, device=device) for c in cells], device=device)
    energy = model(prepare_model_batch(batch, model))["energy"].detach().double().cpu().numpy().reshape(-1)
    per_atom = energy / len(cells[0])
    k = int(np.argmin(per_atom))
    window = slice(max(k - 3, 0), min(k + 4, count))
    c2, c1, _ = np.polyfit(values[window], per_atom[window], 2)
    return {"a": float(-c1 / (2 * c2)), "scan_a": values.tolist(), "scan_energy_per_atom": per_atom.tolist()}


def _copper_ends(a: float):
    """The two unrelaxed ends: fcc copper, 3x3x3 conventional cell with one vacancy; one neighbour hops in.

    The vacancy sits on the site at (a, a, a), well inside the cell; its
    nearest neighbour at (a/2, a/2, a) moves into it, so the hop crosses no
    cell face. Same atom order at both ends, same cell, pbc true.
    """

    from ase.build import bulk

    crystal = bulk("Cu", "fcc", a=a, cubic=True).repeat((COPPER_REPEAT,) * 3)
    positions = crystal.positions
    vacancy = int(np.argmin(np.linalg.norm(positions - np.array([a, a, a]), axis=1)))
    hopper = int(np.argmin(np.linalg.norm(positions - (positions[vacancy] - np.array([a / 2, a / 2, 0.0])), axis=1)))
    site = positions[vacancy].copy()
    reactant = crystal.copy()
    del reactant[vacancy]
    hopper -= hopper > vacancy
    product = reactant.copy()
    moved = product.positions.copy()
    moved[hopper] = site
    product.positions = moved
    return reactant, product, hopper


def save_copper_vacancy_hop(model, path: Path | None = None, a: float | None = None) -> Path:
    """Build the copper vacancy hop with ASE, relax both ends at fixed cell with ``model`` and save them.

    This is how ``data/agent08/copper-vacancy-hop.extxyz`` was made, with
    MACE-MPA-0 (Toolkit's built-in wrapper, cuEquivariance, float32). The
    lattice constant ``a`` is the model's own, from
    ``copper_lattice_constant(model)`` unless given. Both ends are relaxed at
    fixed cell to 0.0002 eV/Å (largest per-atom force norm) and wrapped into
    the cell. Each frame carries ``end``, ``a`` and ``hopping_atom`` in its
    comment line. Returns the path written.
    """

    from ase.io import write

    a = float(a if a is not None else copper_lattice_constant(model)["a"])
    reactant, product, hopper = _copper_ends(a)
    relaxed = _relax(model, [reactant, product], fmax=SAVE_FMAX)
    frames = []
    for atoms, end in zip(relaxed, ("reactant", "product")):
        atoms.wrap()
        atoms.info = {"end": end, "a": round(a, 4), "hopping_atom": int(hopper)}
        frames.append(atoms)
    path = Path(path or COPPER_HOP_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, frames, format="extxyz")
    return path


def load_copper_vacancy_hop():
    """Return ``(reactant, product)``, the two ends of one vacancy hop in fcc copper, as ASE ``Atoms``.

    fcc copper, 3x3x3 conventional cell with one vacancy: 107 atoms. In the
    product one nearest neighbour of the vacancy has moved into it. Both ends
    have the same atoms in the same order, the same fixed cell and pbc true;
    they are relaxed at fixed cell with MACE-MPA-0 and read from the saved
    file ``data/agent08/copper-vacancy-hop.extxyz``.

    It prints what it loads and two notes for the agent:

    copper vacancy hop: fcc copper, 107 atoms, one vacancy; the two ends of
    one hop, built for this course with ASE

    note for your agent: the cell is periodic and stays fixed along the path

    note for your agent: atoms are in the same order at both ends
    """

    from ase.io import read

    frames = {a.info.get("end"): a for a in read(COPPER_HOP_FILE, index=":")}
    ends = []
    for end in ("reactant", "product"):
        atoms = Atoms(
            frames[end].get_chemical_symbols(),
            positions=frames[end].positions.copy(),
            cell=frames[end].cell.array.copy(),
            pbc=True,
        )
        atoms.info["name"] = "copper vacancy hop"
        ends.append(atoms)
    print("\n".join(COPPER_LOADER_LINES))
    return ends[0], ends[1]


if __name__ == "__main__":
    from .agent08_check import main

    sys.exit(main(sys.argv))
