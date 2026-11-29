# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helper interface used by Agent 03, Ready-made.

The module reads top to bottom in three parts:

1. the setup of the notebook: display defaults, the work folder, the agent guide and the
   lesson lines;
2. the loaders: the course crystal set and the default crystal of the temperature ladder;
3. the result helpers, ``visualize_*``, which live in ``helpers/visualize/agent03.py`` and are
   re-exported here.

The step check, ``python -m helpers.agent03 check <step>`` (run from ``notebooks/``), is in
``agent03_check``, with the step contracts (``STEPS``).

Every line a loader, a view or the check prints or raises is in ``MESSAGES``, and the words on
the figures are in ``LABELS``, both in ``agent03_text``.
"""

from __future__ import annotations

import contextlib
import functools
import io
import os
import sys
import warnings
from pathlib import Path

from ._agent03_loaders import build_crystals as _build_crystals
from .agent03_text import LABELS, MESSAGES, _say  # noqa: F401  (tests and the check read them here)
from .common import configure_tutorial as _configure_tutorial
from .visualize.agent03 import (  # the result helpers, re-exported for the notebook
    visualize_batch_speedup,
    visualize_crystal_forces,
    visualize_energy_drift,
    visualize_relaxed_forces,
    visualize_speed_table,
    visualize_start_temperature,
    visualize_temperature_ladder,
)

__all__ = [
    "configure_tutorial",
    "load_crystals",
    "load_copper_crystal",
    "make_work_dir",
    "visualize_batch_speedup",
    "visualize_energy_drift",
    "visualize_relaxed_forces",
    "visualize_start_temperature",
    "visualize_temperature_ladder",
    "prepare_model_batch",
    "visualize_crystal_forces",
    "show_session",
    "visualize_speed_table",
]

# MACE prints this line to stdout each time a model loads from the cache.
_MACE_DEFAULT_LINE = "Using medium MPA-0 model as default MACE-MP model"


def _quiet_mace_default_line() -> None:
    """Drop MACE's "Using medium MPA-0 model as default" line; every other line passes through.

    ``MACEWrapper.from_checkpoint`` calls ``mace.calculators.foundations_models.download_mace_mp_checkpoint``
    at each load, and that function prints the line whenever the checkpoint is not the copy inside the
    mace package: once per model in the setup cell and in the speed step. It is a print, not a warning,
    so no warnings filter reaches it. The function is wrapped once, in its own module, and the wrapper
    drops the line by its text.
    """

    try:
        # The first import of mace raises library notices that do not describe the learner's run
        # (e3nn's TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD notice, torch's "`torch.jit.script` is deprecated").
        # The course guard drops those two and shows every other warning of the import.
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


def _ignore_speed_step_notices() -> None:
    """Ignore two library notices of the speed step, each by message and module.

    MACE warns "To copy construct from a tensor ..." each time a model is converted to cuEquivariance,
    and torch.compile warns that TensorFloat32 is available but not enabled. Neither describes the
    learner's run. Call this after the mace import, so the rules land in front of the "once" rules
    that Toolkit and cuEquivariance set when they are imported.
    """

    warnings.filterwarnings(
        "ignore",
        message=r"To copy construct from a tensor.*",
        category=UserWarning,
        module=r"mace\.modules\.models",
    )
    warnings.filterwarnings(
        "ignore",
        message=r"TensorFloat32 tensor cores for float32 matrix multiplication available but not enabled.*",
        category=UserWarning,
        module=r"torch\._inductor\.compile_fx",
    )


def configure_tutorial() -> None:
    """Apply the course style (light only), drop MACE's repeated default-model line and three library notices."""

    _configure_tutorial()
    _quiet_mace_default_line()
    _ignore_speed_step_notices()


# The work folder. The environment variable ALCHEMI_AGENT03_WORK names another one (for short runs
# that must leave notebooks/agent03_work alone).
WORK_DIR = Path(os.environ.get("ALCHEMI_AGENT03_WORK") or Path(__file__).resolve().parents[1] / "agent03_work")
_DATA = Path(__file__).resolve().parents[1] / "data" / "agent03"
# The saved default crystal of the temperature ladder (data/agent03/README.md).
LADDER_CRYSTAL = _DATA / "ladder-default-Cu-fcc-4x4x4.extxyz"
NOTEBOOK = "notebooks/alchemi-agent-03-ready-made.ipynb"

def make_work_dir() -> Path:
    """Create and return the folder where the agent writes its files."""

    WORK_DIR.mkdir(exist_ok=True)
    return WORK_DIR


# The agent guide every lesson shows at the start (notebooks/AGENT-GUIDE.md).
AGENT_GUIDE = Path(__file__).resolve().parents[1] / "AGENT-GUIDE.md"


def show_session() -> None:
    """Show the agent guide (notebooks/AGENT-GUIDE.md) once, then print the three lines of this
    lesson: notebook, helpers, work in.

    Inside a notebook kernel the guide is shown rendered (Markdown display only); with no IPython
    kernel running (a script) it is printed as text.
    """

    text = AGENT_GUIDE.read_text(encoding="utf-8")
    if _in_kernel():
        from IPython.display import Markdown, display

        display(Markdown(text))
    else:
        print(text.rstrip("\n"))
        print()
    print(_say("session", notebook=NOTEBOOK))


def _in_kernel() -> bool:
    """True inside a running IPython kernel (a notebook), False in a script."""

    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and getattr(shell, "kernel", None) is not None


def prepare_model_batch(batch, model):
    """Apply a model's neighbor hooks before one standalone forward call."""

    from .model_support import prepare_model_batch as implementation

    return implementation(batch, model)


# ---------------------------------------------------------------------------
# The crystal set
# ---------------------------------------------------------------------------


def load_crystals(n: int = 200):
    """Return ``n`` common crystals as a list of ASE ``Atoms`` and print what they are.

    load_crystals: n crystals of 8 to 128 atoms (for n = 200: 8,722 atoms in all): metals,
    semiconductors and salts built with ASE from published lattice constants, every atom
    rattled by 0.1 Å.
    note for your agent: these crystals use float32; a model must use the same precision
    note for your agent: before you time a run, make one warm-up run, so that kernel compilation is
    not counted

    The set is built once from 285 crystals and ``n`` of them are picked evenly,
    so every ``n`` gives a mix of metals, semiconductors and salts of varied size.
    The result is the same on every call. ``n`` above 285 returns all 285. The printed
    counts and sizes are those of the returned list.
    """

    if n < 1:
        raise ValueError(_say("load_crystals_n", n=n))
    frames = _build_crystals()
    if n < len(frames):
        pick = [round(i * (len(frames) - 1) / (n - 1)) for i in range(n)] if n > 1 else [0]
        frames = [frames[i] for i in pick]
    sizes = [len(a) for a in frames]
    print(_say("load_crystals_line", n=len(frames), smallest=min(sizes), largest=max(sizes), total=sum(sizes)))
    print(_say("load_crystals_notes"))
    return frames


def load_copper_crystal():
    """Return the default crystal of the temperature ladder as ASE ``Atoms`` and print what it is.

    load_copper_crystal: fcc copper, 64 atoms, built with ASE from its lattice constant; every
    atom on its lattice site, so it needs no relaxation

    Copper, fcc, 4 x 4 x 4 primitive cells: 64 atoms, periodic on all three axes, every atom
    on its lattice site (no rattle), so the forces are zero and no relaxation is needed. The
    file is ``data/agent03/ladder-default-Cu-fcc-4x4x4.extxyz``; the result is the same on
    every call.
    """

    from ase.io import read

    print(_say("load_copper_crystal_line"))
    return read(LADDER_CRYSTAL)


def main(argv) -> int:
    """Run ``python -m helpers.agent03 check <step>``; the check itself is in ``agent03_check``."""

    from .agent03_check import main as check_main

    return check_main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
