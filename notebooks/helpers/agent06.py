# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helper interface used by Agent 06, Hooked in at every step.

The three molecular complexes and the composed model of the setup cell, the
agent guide and the step-check entry point. The result helpers live in
``helpers.visualize.agent06`` and are re-exported here; the step contracts
live in ``agent06_check``.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .visualize.agent06 import (
    visualize_displacement,
    visualize_frames_and_log,
    visualize_interaction_energy,
    visualize_retired,
    visualize_separation,
)
from .common import configure_tutorial as _configure_tutorial

__all__ = [
    "configure_tutorial",
    "load_run_settings",
    "make_work_dir",
    "prepare_complexes",
    "show_session",
    "visualize_displacement",
    "visualize_frames_and_log",
    "visualize_interaction_energy",
    "visualize_retired",
    "visualize_separation",
]

WORK_DIR = Path(__file__).resolve().parents[1] / "agent06_work"
NOTEBOOK = "notebooks/alchemi-agent-06-hooked-in-at-every-step.ipynb"
AGENT_GUIDE = Path(__file__).resolve().parents[1] / "AGENT-GUIDE.md"

# The three default complexes, in the order of ``complexes``: saved, verified structures
# (see data/agent06/README.md). To change a complex, change its file name here. A second
# choice for the third complex is saved beside it:
# "complex-3-alternative-pyrrole-n-methylpropan-2-imine.xyz".
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "agent06"
DEFAULT_COMPLEX_FILES = (
    "complex-1-phenol-n-methylacetamide.xyz",
    "complex-2-propyne-methyl-azide.xyz",
    "complex-3-phenol-n-methylpropan-2-imine.xyz",
)

# Names of the three complexes, in the order of ``complexes``; filled by prepare_complexes().
COMPLEX_NAMES: list[str] = []
# Fragment A size of each complex, in the order of ``complexes``; filled by prepare_complexes().
FRAGMENT_A_SIZES: list[int] = []
# Interaction energy of each default complex at its starting structure with the composed
# model, in eV, as recorded in the data files; the views read the learner's unit from it.
START_INTERACTION_EV: list[float] = []


def make_work_dir() -> Path:
    """Create and return the folder where the agent writes its files."""

    WORK_DIR.mkdir(exist_ok=True)
    return WORK_DIR


make_work_dir()


def configure_tutorial() -> None:
    """Apply the course plot and display style (light only)."""

    _configure_tutorial()


def _in_kernel() -> bool:
    """True inside a running IPython kernel, such as a notebook's."""

    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and getattr(shell, "kernel", None) is not None


def show_session() -> None:
    """Show the agent guide, ``notebooks/AGENT-GUIDE.md``, once, then the three lines of this lesson.

    Inside a notebook kernel the guide is shown rendered; without a kernel (a
    script) its text is printed.
    """

    guide = AGENT_GUIDE.read_text(encoding="utf-8")
    if _in_kernel():
        from IPython.display import Markdown, display

        display(Markdown(guide))
    else:
        print(guide)
    print(
        f"notebook    {NOTEBOOK}\n"
        "helpers     from helpers import agent06 as helpers\n"
        "work in     notebooks/agent06_work/"
    )


# --------------------------------------------------------------------------
# Saved frames on a CPU
# --------------------------------------------------------------------------


CPU_THREADS = 4  # three complexes, 66 atoms: more threads slow a CPU run down


def _cpu_settings(device) -> None:
    """Settings for the CPU fallback; on a GPU nothing changes.

    The model's neighbor hook is compiled with ``torch.compile``. On a CPU the
    compilation takes longer than the short runs of this notebook, so compiled
    kernels run eagerly. The systems are small, so PyTorch uses at most
    ``CPU_THREADS`` threads: with one thread per core a run takes several
    times longer.
    """

    import torch

    if device.type == "cpu":
        torch.compiler.set_stance("force_eager")
        torch.set_num_threads(min(CPU_THREADS, torch.get_num_threads()))


def _copy_saved_frames_on_cpu() -> None:
    """Make ``HostMemory`` store a copy of each frame when the run is on a CPU.

    ``HostMemory.write`` moves every saved frame to the CPU. From a GPU that is
    a copy. On a CPU the move returns the live tensors, so every saved frame
    would show the last state of the run. With this wrapper a CPU batch is
    cloned before it is stored; a GPU batch goes through unchanged.
    """

    from nvalchemi.dynamics.sinks import HostMemory

    if getattr(HostMemory.write, "_agent06_copies", False):
        return
    original = HostMemory.write

    def write(self, batch, mask=None):
        if batch.device.type == "cpu":
            batch = batch.clone()
        return original(self, batch, mask)

    write._agent06_copies = True
    write.__doc__ = original.__doc__
    HostMemory.write = write


# --------------------------------------------------------------------------
# The complexes and the model
# --------------------------------------------------------------------------


def _device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _composed_model(device):
    """AIMNet2 with a Coulomb term fed by its charges and D3, as composed in "Made to order"."""

    from nvalchemi.models import (
        AIMNet2Wrapper,
        DFTD3ModelWrapper,
        PipelineGroup,
        PipelineModelWrapper,
        PipelineStep,
    )

    from . import agent04  # the Coulomb term and the D3 settings of notebook 04

    aimnet = AIMNet2Wrapper.from_checkpoint(agent04.model_checkpoint(), device=device).eval()
    coulomb = agent04.DirectCoulombAdapter().to(device).eval()
    d3 = DFTD3ModelWrapper(**agent04.d3_settings(), auto_download=False).to(device).eval()
    model = (
        PipelineModelWrapper(
            groups=[
                PipelineGroup(
                    steps=[PipelineStep(aimnet, wire={"charges": "partial_charges"}), coulomb],
                    use_autograd=True,
                ),
                PipelineGroup(steps=[d3], use_autograd=False),
            ],
            neighbor_adaptation="always",
        )
        .to(device)
        .eval()
    )
    aimnet.set_config("active_outputs", {"energy", "forces", "charges"})
    coulomb.set_config("active_outputs", {"energy", "forces"})
    d3.set_config("active_outputs", {"energy", "forces"})
    model.set_config("active_outputs", {"energy", "forces", "charges"})
    return model


def load_default_complexes() -> tuple[list, list[str], list[int]]:
    """Read the three saved default complexes: ``(structures, names, fragment_a_sizes)``.

    ``structures`` are ASE ``Atoms`` at the equilibrium geometry of the NCI Atlas,
    positions in Å. Each pair is neutral, and so is each of its two fragments.
    The first ``fragment_a_sizes[i]`` atoms of structure ``i`` are fragment A.
    """

    from ase.io import read

    structures, names, sizes, recorded = [], [], [], []
    for file in DEFAULT_COMPLEX_FILES:
        atoms = read(DATA_DIR / file, format="extxyz")
        info = atoms.info
        if int(info["charge"]) or int(info["charge_a"]) or int(info["charge_b"]):
            raise ValueError(f"{file}: this notebook uses neutral pairs of neutral fragments")
        split = int(info["fragment_a_size"])
        if not 0 < split < len(atoms):
            raise ValueError(f"{file}: fragment_a_size {split} does not split {len(atoms)} atoms")
        atoms.info = {"charge": 0, "system_name": str(info["name"]), "source": str(info["source"])}
        atoms.pbc = False
        structures.append(atoms)
        names.append(str(info["name"]))
        sizes.append(split)
        recorded.append(float(info["composed_model_ev"]))
    START_INTERACTION_EV[:] = recorded
    return structures, names, sizes


SOURCE = "NCI Atlas (J. Řezáč and contributors, CC BY 4.0)"

# The facts an agent cannot know from the data or the official skill; printed by
# prepare_complexes() after its data line, one line each.
AGENT_NOTES = (
    "in complex i the first fragment_a_sizes[i] atoms are fragment A, the rest fragment B",
    "every complex and each of its fragments is neutral",
    "the complexes are at rest (zero velocities)",
    "stop_step holds -1 for a complex that ran to the end",
)


def _data_line(structures, names) -> str:
    """The loader's line: what the data is, the sizes and the source."""

    sizes = [len(s) for s in structures]
    counts = ", ".join(str(n) for n in sizes[:-1]) + f" and {sizes[-1]}"
    return (
        f"prepare_complexes: three molecular complexes at their equilibrium geometries, "
        f"{counts} atoms: {', '.join(names)}; {SOURCE}; "
        'with the composed model of "Made to order"'
    )


def prepare_complexes():
    """Return ``(complexes, composed_model, fragment_a_sizes)``.

    Prints one line on the data, then one ``note for your agent:`` line for each
    of the facts below that an agent cannot know on its own: the fragment split,
    the charges, that the complexes are at rest, and the ``-1`` convention.

    ``complexes`` is a list of three ``AtomicData``, one molecular complex each,
    at its equilibrium geometry and at rest, on the GPU when there is one. Each
    has an ``energy`` and a ``forces`` field (zeros) and its total ``charge``.
    Positions are in Å. Every complex is neutral, and so is each of its two
    fragments.

    ``composed_model`` is AIMNet2 with its Coulomb and D3 terms, as composed in
    "Made to order". It returns ``energy`` (eV) and ``forces`` (eV/Å).

    ``fragment_a_sizes`` is a list of three ints: the first ``n`` atoms of
    complex ``i`` are fragment A, the rest are fragment B.

    In this notebook a per-complex step index uses ``-1`` for "did not happen":
    ``stop_step`` holds the MD step at which a complex was retired, and ``-1``
    for a complex that ran to the end.
    """

    import torch
    from nvalchemi.data import AtomicData

    device = _device()
    _cpu_settings(device)
    _copy_saved_frames_on_cpu()
    structures, names, fragment_a_sizes = load_default_complexes()
    COMPLEX_NAMES[:] = names
    FRAGMENT_A_SIZES[:] = fragment_a_sizes
    complexes = []
    for structure in structures:
        data = AtomicData.from_atoms(structure, device=device)
        data.add_system_property(
            "energy", torch.zeros((1, 1), dtype=data.positions.dtype, device=device)
        )
        data.add_node_property("forces", torch.zeros_like(data.positions))
        complexes.append(data)
    model = _composed_model(device)
    print(_data_line(structures, names))
    for note in AGENT_NOTES:
        print(f"note for your agent: {note}")
    return complexes, model, fragment_a_sizes


def load_run_settings() -> dict:
    """Return ``run_settings``, the settings of every MD run in this notebook.

    A dict: ``temperature`` 1000.0 (K), ``dt`` 1.0 (fs), ``friction`` 0.01
    (1/fs), ``n_steps`` 1000 (MD steps) and ``seed`` 0 (the random seed of the
    thermostat). Prints the same facts in one line.
    """

    settings = dict(temperature=1000.0, dt=1.0, friction=0.01, n_steps=1000, seed=0)
    print(
        f"run_settings: temperature {settings['temperature']} K, dt {settings['dt']} fs, "
        f"friction {settings['friction']} 1/fs, n_steps {settings['n_steps']} MD steps, seed {settings['seed']}"
    )
    return settings


if __name__ == "__main__":
    from .agent06_check import main

    sys.exit(main(sys.argv[1:]))
