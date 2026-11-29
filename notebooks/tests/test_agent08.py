# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent 08 helper: the notebook against its contracts, the reactions, the views and the check.

No GPU needed. One test loads the model on the CPU (``test_model_gives_second_derivatives``).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

_NOTEBOOK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_NOTEBOOK_DIR))

import IPython.display as ipy_display
from helpers import agent08, agent08_check, agent08_views
from helpers.visualize import agent08 as visualize_module

NOTEBOOK = _NOTEBOOK_DIR / "alchemi-agent-08-paths-of-least-resistance.ipynb"
NAMES = [  # every builder
    "ammonia inversion", "ethane rotation", "corannulene bowl inversion", "HCN to HNC", "malonaldehyde proton transfer",
]
# the lesson's default set since 29 Nov 2026: HCN to HNC and ethane rotation are out, corannulene bowl inversion is in
DEFAULT = ["ammonia inversion", "corannulene bowl inversion", "malonaldehyde proton transfer"]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def shown(monkeypatch):
    """The objects the views pass to IPython's display()."""

    items = []
    monkeypatch.setattr(ipy_display, "display", lambda *objs, **kw: items.extend(objs))
    return items


def _cells() -> list[dict]:
    return json.loads(NOTEBOOK.read_text())["cells"]


def _text(cell: dict) -> str:
    return "".join(cell["source"])


# ---------------------------------------------------------------------------
# The notebook: names, files and helper calls
# ---------------------------------------------------------------------------


def test_every_table_matches_its_contract():
    found: dict[str, list[str]] = {}
    for cell in _cells():
        for row in re.finditer(r"\| output\s*\| (.*?) \|\n\| file\s*\| `agent08_work/(\w+)\.py` \|", _text(cell)):
            found[row.group(2)] = re.findall(r"`(\w+)`", row.group(1))
    assert list(found) == list(agent08_check.STEPS)
    for step, names in found.items():
        assert tuple(names) == agent08_check.STEPS[step].names, step


def test_load_cells_follow_the_step_order():
    solutions = [_text(c) for c in _cells() if c["cell_type"] == "code" and "%load" in _text(c)]
    assert solutions == [
        f"# your agent writes this step here\n# without MCP: %load agent08_work/{spec.file}"
        for spec in agent08_check.STEPS.values()
    ]


RESULTS_CALLS = {  # pre-filled in the lesson (educator, 29 Nov 03:26): the results cell of each step and its call
    "a08-09": "helpers.visualize_paths(paths, reaction_names)",
    "a08-15": "helpers.visualize_neb_log(neb_log, reaction_names)\n"
    "helpers.visualize_energy_profiles(relaxed_paths, path_energy, reaction_names, barriers, converged)",
    "a08-22": "helpers.visualize_saddle_table(saddle_table)",
    "a08-30": "helpers.visualize_vacancy_hop(hop_path, hop_barrier)",
}
ASK = "🔍 Ask your agent to analyze the results."
ANALYSIS = "*Your agent writes its analysis here. Without MCP, paste it from the chat.*"


def test_one_results_cell_per_step_and_no_show_row_or_done_when():
    """SPEC-V2: a results cell replaces the show cells; the show row and every Done when line go."""

    texts = [_text(c) for c in _cells()]
    cells = _cells()
    results = [c for k, c in enumerate(cells) if k + 1 < len(cells) and cells[k + 1]["id"].endswith("-ask")]
    # the results cell holds the helper call(s) of its step, pre-filled, without outputs in the learner notebook
    assert [(c["id"], c["cell_type"], _text(c), c["outputs"]) for c in results] == [
        (cid, "code", call, []) for cid, call in RESULTS_CALLS.items()
    ]
    assert not any("placeholder for agentic output" in t or t.startswith("# ask your agent") for t in texts)
    assert not any("| show |" in t or "Done when" in t for t in texts)
    shown = [t for t in texts if "helpers.visualize_" in t]
    assert shown == list(RESULTS_CALLS.values())


def test_every_step_has_a_request_a_results_cell_and_an_analysis_cell():
    """Results cell, request, then the analysis cell; the lesson writes no reading line (educator, 29 Nov 03:22:
    "only agent do explanations"; 03:26: results cells pre-filled, the request after them)."""

    texts = [_text(c) for c in _cells()]
    cells = [i for i, t in enumerate(texts) if t.startswith("*Your agent writes its analysis here.")]
    assert len(cells) == 4
    for i, call in zip(cells, RESULTS_CALLS.values()):
        assert texts[i] == ANALYSIS
        assert texts[i - 1] == ASK
        assert texts[i - 2] == call
    for removed in ("Each row is one path.", "Each path stopped at its own step", "Read one path from end to end"):
        assert not any(removed in t for t in texts)
    ask = "🔍 Ask your agent to analyze the results."
    assert [t for t in texts if "Ask your agent" in t][:3] == [ask] * 3
    assert texts.count(ask) == 4
    assert not any("For a reaction of your own" in t for t in texts)


def test_an_analysis_request_follows_every_solution_cell():
    """Order of every step (educator, 29 Nov 03:26): solution cell, results cell with the helper call, the request
    (id <solution id>-ask), the analysis cell."""

    cells = _cells()
    solutions = [k for k, cell in enumerate(cells) if _text(cell).startswith("# your agent writes this step here")]
    assert len(solutions) == 4
    for k, call in zip(solutions, RESULTS_CALLS.values()):
        results, request, analysis = cells[k + 1], cells[k + 2], cells[k + 3]
        assert results["cell_type"] == "code" and _text(results) == call
        assert request["cell_type"] == "markdown" and request["id"] == cells[k]["id"] + "-ask" and _text(request) == ASK
        assert analysis["cell_type"] == "markdown" and _text(analysis) == ANALYSIS


def test_setup_cell_is_what_the_check_runs():
    setup = next(_text(c) for c in _cells() if "make_work_dir" in _text(c))
    assert setup == agent08_check.SETUP_CELL


def test_every_helper_call_in_the_notebook_exists():
    calls = set()
    for cell in _cells():
        if cell["cell_type"] == "code":
            calls |= set(re.findall(r"helpers\.(\w+)\(", _text(cell)))
    assert calls == {
        "configure_tutorial", "make_work_dir", "load_model", "load_reactions", "load_neb_settings",
        "show_reactions", "visualize_paths", "visualize_neb_log", "visualize_energy_profiles",
        "visualize_saddle_table", "visualize_vacancy_hop",
    }
    for name in calls:
        assert callable(getattr(agent08, name)), name
        assert name in agent08.__all__, name


def test_visualize_helpers_take_the_names_their_step_returns():
    """Each result helper lives in helpers/visualize/agent08.py, is re-exported, and takes the step's names."""

    import inspect

    from helpers.visualize import agent08 as visualize

    code = "\n".join(_text(c) for c in _cells() if c["cell_type"] == "code")
    assert "helpers.show_reactions(reactants, products, reaction_names)" in code
    want = {
        "visualize_paths": ["paths", "reaction_names"],
        "visualize_neb_log": ["neb_log", "reaction_names"],
        "visualize_energy_profiles": ["relaxed_paths", "path_energy", "reaction_names", "barriers", "converged"],
        "visualize_saddle_table": ["saddle_table"],
        "visualize_vacancy_hop": ["hop_path", "hop_barrier"],
    }
    assert set(visualize.__all__) == set(want)
    for name, params in want.items():
        helper = getattr(visualize, name)
        assert getattr(agent08, name) is helper and name in agent08.__all__
        assert list(inspect.signature(helper).parameters) == params
        assert "Takes" in helper.__doc__ and "Prints one line" in helper.__doc__
    for old in ("show_paths", "show_neb_log", "plot_energy_profiles", "show_saddle_table"):
        assert not hasattr(agent08, old) and not hasattr(agent08_views, old) and not hasattr(visualize, old)


def test_cells_have_ids_and_no_saved_outputs():
    cells = _cells()
    ids = [c["id"] for c in cells]
    # numbered cells; the top graphic carries an id of its own
    assert all(re.fullmatch(r"a08-(\d\d|\d\d-ask|top|strip|new-\d|settings)", i) for i in ids)
    # the order of the plan of 28 Nov: the Fine control cell a08-16 follows the analysis of its step
    assert len(set(ids)) == len(ids)
    assert ids == [
        "a08-02", "a08-top", "a08-03", "a08-04", "a08-settings", "a08-06",
        "a08-07", "a08-08", "a08-09", "a08-08-ask", "a08-new-2", "a08-10",
        "a08-11", "a08-12", "a08-13", "a08-14", "a08-15", "a08-14-ask", "a08-new-4", "a08-16", "a08-18",
        "a08-19", "a08-20", "a08-21", "a08-22", "a08-21-ask", "a08-new-6", "a08-23",
        "a08-26", "a08-27", "a08-28", "a08-29", "a08-30", "a08-29-ask", "a08-31", "a08-25", "a08-24",
    ]
    assert ids[:5] == ["a08-02", "a08-top", "a08-03", "a08-04", "a08-settings"]
    for cell in cells:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
        assert "—" not in _text(cell) and "·" not in _text(cell)


def test_step_tables_have_the_common_form():
    """Inputs separated by semicolons, outputs by commas, the file last."""

    rows = [m.group(1) for c in _cells() for m in re.finditer(r"\| data \| (.*?) \|", _text(c))]
    assert rows == ["`reactants`; `products`", "`paths`", "`relaxed_paths`"]


def test_the_settings_table_gives_every_key_with_its_value():
    """The cell after the setup cell lists neb_settings as a table the learner passes to the agent."""

    text = next(_text(c) for c in _cells() if c["id"] == "a08-settings")
    assert text.startswith("> 💡 **Hint**\n>\n> Settings to pass to your agent:")  # a Hint box (educator, 29 Nov)
    rows = re.findall(r"^> \| `(\w+)` \| ([^|]+) \|", text, flags=re.M)
    assert [key for key, _ in rows][1:] == list(agent08.NEB_SETTINGS)
    values = {key: value.strip().split()[0] for key, value in rows[1:]}
    assert {key: float(v) for key, v in values.items()} == {k: float(v) for k, v in agent08.NEB_SETTINGS.items()}


def test_the_check_runs_the_settings_the_notebook_shows(capsys):
    assert agent08_check.NEB_SETTINGS_LINE in agent08_check.SETUP_CELL
    ns: dict = {"helpers": agent08}
    exec(agent08_check.NEB_SETTINGS_LINE, ns)
    assert capsys.readouterr().out == (
        "neb_settings: num_images 8 (both ends included), fmax 0.003 eV/Å, regular_fmax 0.03 eV/Å, n_steps 600\n"
    )
    assert agent08.load_neb_settings() is not agent08.load_neb_settings()  # a new dict at every call
    assert ns["neb_settings"] == {"num_images": 8, "fmax": 0.003, "regular_fmax": 0.03, "n_steps": 600}
    assert ns["neb_settings"]["num_images"] % 2 == 0  # no image starts on the saddle of a symmetric path
    # the chain that keeps the saddle test from being circular: ends < NEB stop < saddle tolerance
    assert agent08.RELAX_FMAX < ns["neb_settings"]["fmax"] < agent08_check.SADDLE_FORCE_TOLERANCE


def test_after_lists_follow_step_order():
    """The molecular steps run on the files before them; the vacancy hop has its own data and model."""

    order = [step for step in agent08_check.STEPS if step != "vacancy_hop"]
    for step in order:
        assert list(agent08_check.STEPS[step].after) == order[: order.index(step)], step
    assert agent08_check.STEPS["vacancy_hop"].after == ()


def test_show_session_in_a_kernel_renders_the_guide_once(capsys, monkeypatch):
    """Inside a notebook kernel: the guide as Markdown only, then the three lines of this lesson."""

    import IPython

    rendered = []
    monkeypatch.setattr(IPython, "get_ipython", lambda: object())
    monkeypatch.setattr(ipy_display, "display", lambda *objs, **kw: rendered.extend(objs))
    agent08.show_session()
    guide = (_NOTEBOOK_DIR / "AGENT-GUIDE.md").read_text(encoding="utf-8")
    assert len(rendered) == 1 and isinstance(rendered[0], ipy_display.Markdown) and rendered[0].data == guide
    assert capsys.readouterr().out == (
        "  notebook    notebooks/alchemi-agent-08-paths-of-least-resistance.ipynb\n"
        "  helpers     from helpers import agent08 as helpers\n"
        "  work in     notebooks/agent08_work/\n"
    )


def test_show_session_text(capsys):
    """No IPython kernel (a script or the step check): the guide as plain text, then the three lesson lines."""

    agent08.show_session()
    guide = (_NOTEBOOK_DIR / "AGENT-GUIDE.md").read_text(encoding="utf-8")
    assert capsys.readouterr().out == (
        guide.rstrip("\n") + "\n\n"
        "  notebook    notebooks/alchemi-agent-08-paths-of-least-resistance.ipynb\n"
        "  helpers     from helpers import agent08 as helpers\n"
        "  work in     notebooks/agent08_work/\n"
    )


def test_every_step_name_is_its_file_name_without_py():
    """The session line says <step> is the file name without .py."""

    for step, spec in agent08_check.STEPS.items():
        assert spec.file == f"{step}.py"


def test_make_work_dir_creates_the_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(agent08, "WORK_DIR", tmp_path / "agent08_work")
    assert agent08.make_work_dir() == tmp_path / "agent08_work"
    assert (tmp_path / "agent08_work").is_dir()


def test_default_work_dir_is_notebooks_agent08_work():
    assert agent08.WORK_DIR == _NOTEBOOK_DIR / "agent08_work"
    assert (_NOTEBOOK_DIR / agent08.NOTEBOOK.removeprefix("notebooks/")).exists()


# ---------------------------------------------------------------------------
# The reactions
# ---------------------------------------------------------------------------


def test_four_reactions_with_matched_atoms():
    assert list(agent08.REACTIONS) == NAMES
    formulas = []
    for build in agent08.REACTIONS.values():
        a, b = build()
        assert a.get_chemical_symbols() == b.get_chemical_symbols()
        formulas.append(a.get_chemical_formula())
    assert formulas == ["H3N", "C2H6", "C20H10", "CHN", "C3H4O2"]


def test_corannulene_ends_are_mirror_bowls_with_the_atoms_kept():
    a, b = agent08.REACTIONS["corannulene bowl inversion"]()
    assert a.get_chemical_formula() == "C20H10" and len(a) == 30
    assert a.get_chemical_symbols() == b.get_chemical_symbols()
    assert np.allclose(b.positions, a.positions * np.array([1.0, 1.0, -1.0]))
    hub, rim = a.positions[:5], a.positions[10:20]
    assert hub[:, 2].mean() > rim[:, 2].mean()  # a bowl: hub above the rim, the product below
    from ase.neighborlist import natural_cutoffs, neighbor_list

    for saved in agent08._saved_ends(["corannulene bowl inversion"]):  # the relaxed ends: corannulene's bonds
        first, _ = neighbor_list("ij", saved[0], natural_cutoffs(saved[0], mult=1.1))
        counts = np.bincount(first, minlength=30)
        assert counts[:20].tolist() == [3] * 20 and counts[20:].tolist() == [1] * 10  # three neighbours per C


def test_ammonia_product_is_the_mirror_image_with_h_kept():
    a, b = agent08.REACTIONS["ammonia inversion"]()
    assert np.allclose(a.positions[1:], b.positions[1:])
    plane = a.positions[1:].mean(0)
    normal = np.cross(a.positions[2] - a.positions[1], a.positions[3] - a.positions[1])
    assert np.isclose((a.positions[0] - plane) @ normal, -(b.positions[0] - plane) @ normal)


def test_ethane_turn_is_split_between_the_methyls():
    a, b = agent08.REACTIONS["ethane rotation"]()
    assert np.allclose(a.positions[:2], b.positions[:2])  # the carbons stay
    moved = np.linalg.norm(a.positions - b.positions, axis=1)
    assert np.allclose(moved[2:], moved[2], atol=1e-3) and moved[2] > 0.5  # every H moves the same way
    assert np.allclose(a.get_all_distances()[0, 2:5], b.get_all_distances()[0, 2:5])  # each methyl turns rigidly


def test_hcn_keeps_a_turned_axis_so_the_h_goes_around_the_bond():
    a, b = agent08.REACTIONS["HCN to HNC"]()
    axis_a, axis_b = a.positions[2] - a.positions[1], b.positions[2] - b.positions[1]
    cosine = axis_a @ axis_b / np.linalg.norm(axis_a) / np.linalg.norm(axis_b)
    assert np.isclose(np.degrees(np.arccos(cosine)), 60.0, atol=0.5)
    middle_h = 0.5 * (a.positions[0] + b.positions[0])
    bond = 0.5 * (a.positions[1:] + b.positions[1:])
    assert np.linalg.norm(middle_h - bond, axis=1).min() > 0.7  # Å, clear of both heavy atoms


def test_lay_over_puts_a_turned_copy_back():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(6, 3))
    turn = agent08._rotate_about(q, q.mean(0), np.array([0.3, -1.0, 0.5]), 77.0) + np.array([1.0, 2.0, -3.0])
    assert np.allclose(agent08._lay_over(turn, q), q, atol=1e-8)


def test_unknown_reaction_is_refused():
    with pytest.raises(ValueError, match="Unknown reaction 'water splitting'"):
        agent08.load_reactions(model=None, names=["water splitting"])


def _aimnet2_weights() -> bool:
    """True when the notebook's AIMNet2 checkpoint is on this machine, so loading it downloads nothing."""

    try:
        from aimnet.calculators import model_registry as registry
    except Exception:
        return False
    agent08.configure_tutorial()  # sets AIMNET_CACHE_DIR to the course runtime where the course prepared it
    try:
        name = registry.resolve_registry_model_name(agent08.MODEL_NAME)
        file = registry.load_model_registry()["models"][name]["file"]
    except Exception:
        return False
    bundled = Path(registry.__file__).parent / "assets" / file
    cache = Path(os.environ.get("AIMNET_CACHE_DIR") or Path.home() / ".cache" / "aimnet")
    return (cache / file).is_file() or bundled.is_file()


def _needs_aimnet2() -> None:
    pytest.importorskip("aimnet")
    if not _aimnet2_weights():
        pytest.skip("AIMNet2 weights are not on this machine")


def test_the_model_is_aimnet2_with_its_coulomb_term():
    """The notebook's model is AIMNet2 with its Coulomb term, whatever the environment says."""

    import inspect

    assert list(inspect.signature(agent08.load_model).parameters) == ["device"]
    assert "os.environ" not in inspect.getsource(agent08.load_model)
    assert "AIMNet2 with its Coulomb term" in agent08.load_model.__doc__
    assert agent08.REACTIONS_FILE.name == "reactions-v2.extxyz"


def test_the_shipping_model_reads_the_saved_ends_and_gives_a_dense_hessian():
    """The notebook's model: the saved ends pass the loader's limit as read, and compute_hessian works."""

    torch = pytest.importorskip("torch")
    _needs_aimnet2()
    from helpers.model_support import prepare_model_batch
    from nvalchemi.data import AtomicData, Batch

    agent08.configure_tutorial()
    model = agent08.load_model("cpu")
    reactants, products = agent08._saved_ends(NAMES)
    assert max(agent08.largest_forces(model, reactants + products)) <= agent08.RELAX_FMAX  # no relaxation needed
    batch = Batch.from_data_list([AtomicData.from_atoms(reactants[0], device="cpu")], device="cpu")
    hessian = model.compute_hessian(prepare_model_batch(batch, model))["hessian"]
    assert bool(torch.isfinite(hessian).all())


def _setup_in_a_fresh_interpreter() -> subprocess.CompletedProcess:
    """The setup cell's model and loader in a new Python, from notebooks/, as the kernel runs them."""

    code = (
        "from helpers import agent08 as helpers\n"
        "helpers.configure_tutorial()\n"
        "model = helpers.load_model('cpu')\n"
        "helpers.load_reactions(model)\n"
        "print('groups', len(model.groups))\n"
    )
    full = {k: v for k, v in os.environ.items() if not k.startswith("ALCHEMI_AGENT08")}
    full.update(CUDA_VISIBLE_DEVICES="")
    return subprocess.run(
        [sys.executable, "-c", code], cwd=_NOTEBOOK_DIR, env=full, capture_output=True, text=True, timeout=600, check=False
    )


def test_the_setup_model_is_one_group_and_prints_no_aimnet2_warning():
    """The notebook's model is one group (AIMNet2 + Coulomb), and the Toolkit aimnet2.py warning
    "Converting a tensor with requires_grad=True to a scalar" does not reach stderr."""

    _needs_aimnet2()
    done = _setup_in_a_fresh_interpreter()
    assert done.returncode == 0, done.stderr[-2000:]
    assert "groups 1" in done.stdout
    assert "Converting a tensor with requires_grad=True to a scalar" not in done.stderr


def test_load_model_puts_the_root_logger_level_back(capsys):
    """Loading AIMNet2 sets the root logger to INFO; load_model restores the level and keeps the handlers."""

    import logging

    _needs_aimnet2()
    agent08.configure_tutorial()
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    try:
        root.setLevel(logging.WARNING)
        capsys.readouterr()
        agent08.load_model("cpu")
        assert capsys.readouterr().out == "model: AIMNet2 with its Coulomb term\n"
        assert root.level == logging.WARNING
        assert all(h in root.handlers for h in handlers)
    finally:
        root.setLevel(level)


def test_configure_tutorial_installs_the_aimnet2_warning_filter():
    import warnings

    with warnings.catch_warnings():
        agent08.configure_tutorial()
        hits = [f for f in warnings.filters if f[0] == "ignore" and f[1] is not None
                and f[1].match("Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.")]
        assert hits and hits[0][3] is not None and hits[0][3].match("nvalchemi.models.aimnet2")


def test_load_reactions_says_the_ends_are_already_laid_over():
    assert "already laid over each other" in agent08.load_reactions.__doc__


def test_saved_default_reactions_match_the_builders():
    """data/agent08/reactions-v2.extxyz: two frames per reaction, the atoms of the builders, in their order."""

    from ase.io import read

    frames = read(agent08.REACTIONS_FILE, index=":")
    assert [(f.info["reaction"], f.info["end"]) for f in frames] == [
        (name, end) for name in NAMES for end in ("reactant", "product")
    ]
    reactants, products = agent08._saved_ends(NAMES)
    for name, a, b in zip(NAMES, reactants, products):
        built, _ = agent08.REACTIONS[name]()
        assert a.get_chemical_symbols() == b.get_chemical_symbols() == built.get_chemical_symbols(), name
    assert agent08._saved_ends(["no such reaction"]) is None
    assert (agent08.DATA_DIR / "README.md").is_file()


def test_relax_refuses_ends_that_did_not_get_there(monkeypatch):
    """The loader measures what it relaxed and raises when a force is still above the limit."""

    _needs_aimnet2()
    agent08.configure_tutorial()
    model = agent08.load_model("cpu")
    a, b = agent08.REACTIONS["ammonia inversion"]()
    with pytest.raises(RuntimeError, match="did not relax: the largest force on an atom is .* after 1 steps"):
        agent08._relax(model, [a, b], fmax=1.0e-9, max_steps=1)


def test_loader_gives_tight_ends_from_the_saved_file():
    _needs_aimnet2()
    agent08.configure_tutorial()
    model = agent08.load_model("cpu")
    reactants, products, names = agent08.load_reactions(model)
    assert names == DEFAULT == list(agent08.DEFAULT_REACTIONS)
    assert max(agent08.largest_forces(model, reactants + products)) <= agent08.RELAX_FMAX == 0.0005


def test_loader_prints_its_data_line_and_the_notes_for_the_agent(capsys):
    _needs_aimnet2()
    agent08.configure_tutorial()
    model = agent08.load_model("cpu")
    capsys.readouterr()
    agent08.load_reactions(model)
    assert capsys.readouterr().out == (
        "reactions: 3 reactions of 4 to 30 atoms (ammonia inversion, corannulene bowl inversion, "
        "malonaldehyde proton transfer), a relaxed reactant and product for each; built for this course "
        "with ASE, no outside data\n"
        "note for your agent: atoms are in the same order at both ends and the two ends already lie over "
        "each other; do not align them again\n"
    )


def test_model_gives_second_derivatives():
    """The Coulomb term of the notebook's model accepts Toolkit's Hessian request."""

    torch = pytest.importorskip("torch")
    _needs_aimnet2()
    from nvalchemi.data import AtomicData, Batch

    agent08.configure_tutorial()
    model = agent08.load_model("cpu")
    a, _ = agent08.REACTIONS["ammonia inversion"]()
    batch = Batch.from_data_list([AtomicData.from_atoms(a, device="cpu")], device="cpu")
    from helpers.model_support import prepare_model_batch

    batch = prepare_model_batch(batch, model)  # compute_hessian reads the neighbor data of the batch
    out = model(batch)
    assert tuple(out["energy"].reshape(-1).shape) == (1,) and tuple(out["forces"].shape) == (4, 3)
    hessian = model.compute_hessian(batch)["hessian"]
    assert hessian.numel() == (3 * 4) ** 2 and bool(torch.isfinite(hessian).all())


# ---------------------------------------------------------------------------
# A batch of paths for the views and the check, without Toolkit
# ---------------------------------------------------------------------------


class FakeBatch:
    """The few fields of a Batch of paths that the views and the check read."""

    def __init__(self, images_per_path, atoms_per_path, positions=None, **fields):
        counts = [n for n, m in zip(atoms_per_path, images_per_path) for _ in range(m)]
        self.group_layout = SimpleNamespace(num_graphs_per_group=np.asarray(images_per_path))
        self.num_nodes_per_graph = np.asarray(counts)
        self.num_graphs, self.num_nodes = len(counts), sum(counts)
        self.atomic_numbers = np.ones(sum(counts), dtype=int)
        rng = np.random.default_rng(1)
        self.positions = rng.normal(size=(sum(counts), 3)) if positions is None else positions
        for name, value in fields.items():
            setattr(self, name, value)

    def clone(self):
        return self


def _write_log(path: Path, rows: list[tuple]) -> Path:
    lines = ["step,group_idx,status,fmax,energy_barrier,highest_interior_image_idx,path_length"]
    lines += [f"{float(s)},{float(g)},{float(st)},{f},0.1,2.0,1.0" for s, g, st, f in rows]
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def neb_log(tmp_path):
    """Two paths: the first stops at step 2 and keeps its row; the second runs out at step 4."""

    rows = []
    for step in range(5):
        rows.append((step, 0, 2 if step >= 2 else 1, [1.0, 0.3, 0.04, 0.04, 0.04][step]))
        rows.append((step, 1, 1, [2.0, 1.0, 0.6, 0.5, 0.44][step]))
    return _write_log(tmp_path / "neb_log.csv", rows)


# ---------------------------------------------------------------------------
# The views
# ---------------------------------------------------------------------------


def test_stop_is_the_first_finished_row_not_the_last(neb_log):
    data = agent08_views.neb_log_data(neb_log, ["a", "b"])
    assert [d["stop_step"] for d in data] == [2, 4]
    assert [d["stop_force"] for d in data] == [0.04, 0.44]
    assert list(data[0]["steps"]) == [0, 1, 2]  # the repeated rows after the stop are left out


def test_neb_log_accepts_a_string_and_refuses_other_files(neb_log, tmp_path):
    assert agent08_views.neb_log_rows(str(neb_log), ["a", "b"])[1] == [["a", 2, "0.0400"], ["b", 4, "0.4400"]]
    with pytest.raises(FileNotFoundError, match="does not exist"):
        agent08_views.read_neb_log(tmp_path / "missing.csv")
    other = tmp_path / "other.csv"
    other.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="not an NEB diagnostics file"):
        agent08_views.read_neb_log(other)
    with pytest.raises(ValueError, match="reaction_names has 3 names; there are 2 paths"):
        agent08_views.neb_log_data(neb_log, ["a", "b", "c"])


def test_neb_log_figure_has_one_panel_per_path_and_a_dot_at_the_stop(neb_log):
    figure = agent08_views.build_neb_log_figure(neb_log, ["a", "b"])
    assert [axis.get_title(loc="left") for axis in figure.axes] == ["a", "b"]
    assert figure.axes[0].get_ylabel() == "Force [eV/Å]" and figure.axes[0].get_xlabel() == "Step"
    assert figure.axes[0].get_yscale() == "log"
    dot = figure.axes[0].lines[1]
    assert list(dot.get_xdata()) == [2] and list(dot.get_ydata()) == [0.04]
    assert figure.axes[0].get_ylim() == figure.axes[1].get_ylim()


def test_profiles_are_relative_to_the_first_image_in_kcal_per_mol():
    torch = pytest.importorskip("torch")
    batch = FakeBatch([3, 4], [2, 3])
    energy = torch.tensor([[-10.0], [-9.9], [-10.0], [-5.0], [-4.0], [-4.5], [-4.8]])  # eV, (n, 1)
    data = agent08_views.profile_data(batch, energy, ["a", "b"], torch.tensor([0.1, 1.0]), [torch.tensor(True), torch.tensor(False)])
    assert np.allclose(data[0]["energy"], [0.0, 0.1 * 23.0605, 0.0], atol=1e-4)
    assert data[1]["top"] == 1 and np.isclose(data[1]["barrier"], 23.0605)
    assert [d["converged"] for d in data] == [True, False]


def test_profiles_refuse_a_wrong_length():
    batch = FakeBatch([3, 4], [2, 3])
    with pytest.raises(ValueError, match="path_energy has 6 values; relaxed_paths has 7 images"):
        agent08_views.profile_data(batch, np.zeros(6), ["a", "b"], [0, 0], [True, True])
    with pytest.raises(ValueError, match="barriers has 3 values; there are 2 paths"):
        agent08_views.profile_data(batch, np.zeros(7), ["a", "b"], [0, 0, 0], [True, True])


def test_profile_titles_give_the_barrier_and_the_state():
    batch = FakeBatch([3, 3], [2, 3])
    figure = agent08_views.build_energy_profiles_figure(
        batch, np.array([0, 0.5, 0, 0, 0.2, 0.1]), ["a", "b"], np.array([0.5, 0.2]), np.array([True, False])
    )
    assert [axis.get_title(loc="left") for axis in figure.axes] == [
        "a\n11.53 kcal/mol, converged",
        "b\n4.61 kcal/mol, not converged",
    ]
    assert figure.axes[0].get_ylabel() == "Energy [kcal/mol]" and figure.axes[1].get_xlabel() == "Image"


def test_figures_use_the_course_font_and_size(neb_log):
    figure = agent08_views.build_neb_log_figure(neb_log, ["a", "b"])
    assert figure.get_size_inches()[0] == pytest.approx(9.2)
    axis = figure.axes[0]
    with agent08_views._course_style():  # the family is resolved when the figure is drawn
        assert axis.xaxis.label.get_fontname() == "Open Sans"
        assert axis.yaxis.label.get_fontname() == "Open Sans"
    assert axis.xaxis.label.get_fontsize() == pytest.approx(12.24)  # 17 px


def test_plots_show_one_picture_with_alt_text_and_the_table(neb_log, shown):
    agent08.visualize_neb_log(neb_log, ["a", "b"])
    picture, table = (item.data for item in shown)
    assert picture.count("<img ") == 1 and "max-width:920px" in picture
    assert f'alt="{agent08_views.LABELS["neb_log"]["alt"]}"' in picture
    assert "<th style='text-align:left'>Stopped at step</th>" in table and "<td style='text-align:left'>0.4400</td>" in table


def test_each_view_prints_one_plain_line_with_what_its_analysis_asks_for(neb_log, shown, capsys):
    """The agent does not run cells: the quantities of each analysis task are printed as text."""

    pd = pytest.importorskip("pandas")
    agent08.visualize_paths(FakeBatch([8, 8], [4, 3]), ["a", "b"])
    assert capsys.readouterr().out == "paths: 2 in one Batch; images per path: a 8; b 8\n"
    agent08.visualize_neb_log(neb_log, ["a", "b"])
    line = capsys.readouterr().out
    assert line == "stopped at step (first step finished): a 2; b 4\n"
    batch = FakeBatch([3, 3], [2, 2])
    energy = np.array([0.0, 0.5, 0.1, 1.0, 1.2, 0.9])
    agent08.visualize_energy_profiles(batch, energy, ["a", "b"], [0.5, 0.2], [True, False])
    assert capsys.readouterr().out == (
        "barriers: a 0.5000 eV (11.53 kcal/mol), converged yes; b 0.2000 eV (4.61 kcal/mol), converged no\n"
    )
    table = pd.DataFrame(
        {"path": ["a", "a", "b"], "image": [0, 1, 0], "n_imaginary": [0, 1, 0], "saddle": ["no", "yes", "no"]}
    )
    agent08.visualize_saddle_table(table)
    assert capsys.readouterr().out == "saddle points (images marked yes): a image 1 (imaginary modes: 1); b none\n"
    agent08.visualize_saddle_table([{"n": 1, "saddle": "no"}])
    assert capsys.readouterr().out.startswith("saddle_table has no path")


def test_the_visualize_module_lists_only_its_helpers():
    """An agent that lists the module sees the visualize_* helpers; the rest is private."""

    public = [n for n in dir(visualize_module) if not n.startswith("_")]
    assert public == sorted(visualize_module.__all__) == [
        "visualize_energy_profiles", "visualize_neb_log", "visualize_paths", "visualize_saddle_table",
        "visualize_vacancy_hop",
    ]


def test_paths_table_has_one_row_per_path():
    batch = FakeBatch([9, 9], [4, 8])
    assert agent08_views.paths_rows(batch, ["a", "b"]) == (["Path", "Images", "Atoms"], [["a", 9, 4], ["b", 9, 8]])
    with pytest.raises(ValueError, match="has no groups"):
        agent08_views.images_per_path(SimpleNamespace())


def test_player_has_one_card_per_path_and_counts_images():
    markup = agent08_views.paths_player_markup(FakeBatch([5, 7], [4, 8]), ["first path", "second path"])
    assert markup.count("<iframe") == 1 and "mountPlayer" in markup
    assert "first path" in markup and "second path" in markup
    assert "&quot;step_word&quot;:&quot;Image&quot;" in markup  # the counter reads "Image 1 / 8"


def test_reactions_view_mounts_both_ends_of_every_reaction():
    pairs = [build() for build in agent08.REACTIONS.values()]
    markup = agent08_views.reactions_markup([a for a, _ in pairs], [b for _, b in pairs], NAMES)
    assert markup.count("<iframe") == 1 and markup.count("AlchemiViewer.mountStructure(") == 2 * len(agent08.REACTIONS)
    for word in NAMES + ["reactant", "product"]:
        assert word in markup
    with pytest.raises(ValueError, match="5 reactants and 3 products"):
        agent08_views.reactions_markup([a for a, _ in pairs], [b for _, b in pairs][:3], NAMES)


def test_only_the_bowl_flip_is_shown_side_on():
    """Corannulene's bowl turns side-on in the cards and the player; the other molecules keep the viewer's turn."""

    from ase.io import read

    frames = read(agent08.REACTIONS_FILE, index=":")
    ends = {}
    for atoms in frames:
        ends.setdefault(atoms.info["reaction"], {})[atoms.info["end"]] = atoms
    side_on = [n for n in NAMES if agent08_views._side_on_turn(ends[n]["reactant"].positions, ends[n]["product"].positions)]
    assert side_on == ["corannulene bowl inversion"]
    turn = agent08_views._side_on_turn(ends[side_on[0]]["reactant"].positions, ends[side_on[0]]["product"].positions)
    hydrogen = np.asarray(ends[side_on[0]]["reactant"].get_chemical_symbols()) == "H"
    for end, sign in (("reactant", 1), ("product", -1)):  # z is up the screen: the rim (H) above the hub, then below
        z = turn(ends[side_on[0]][end].positions)[:, 2]
        assert sign * (z[hydrogen].mean() - z[~hydrogen].mean()) > 0.3
    markup = agent08_views.reactions_markup(
        [ends[n]["reactant"] for n in DEFAULT], [ends[n]["product"] for n in DEFAULT], DEFAULT
    )
    assert len(re.findall(r"&quot;periodic&quot;:\s?true", markup)) == 2  # the two corannulene cards only


def test_saddle_table_is_shown_as_it_is_grouped_by_path():
    pd = pytest.importorskip("pandas")
    table = pd.DataFrame(
        {"path": ["a", "a", "b <c>"], "image": [0, 1, 0], "fmax": [0.001665, 0.5, 0.25], "saddle": ["no", "yes", "no"]}
    )
    markup = agent08_views.saddle_table_html(table)
    assert markup.count("colspan='3'") == 2 and "b &lt;c&gt;" in markup
    assert "0.0017" in markup and markup.count("<td style='text-align:left'>yes</td>") == 1
    heads = re.findall(r"<th style='text-align:left'>([^<]*)</th>", markup.split("<tbody>")[0])
    assert heads == ["Saddle point", "Image", "Largest force [eV/Å]"]  # the verdict first
    assert "unexpected: no image of b &lt;c&gt; is a saddle point in this table" in markup
    assert "unexpected: no image of a " not in markup
    rows = [{"n": 1, "saddle": "no"}, {"n": 2, "saddle": "yes"}]  # no path column: one plain table and a line
    plain = agent08_views.saddle_table_html(rows)
    assert plain.count("<tr>") == 3 and plain.startswith("<p style='margin:4px 0'>saddle_table has no column that names the path")


def test_saddle_view_headers_have_units_and_one_number_format():
    """Readable headers with units, one number format, the verdict first (visible at 920 px)."""

    pd = pytest.importorskip("pandas")
    sample = pd.DataFrame({
        "path": ["a"], "image": [0], "energy_eV": [-1539.774862], "fmax_eV_per_A": [2.2e-5], "stationary": ["yes"],
        "lowest_freq_cm1": [-1002.605], "second_freq_cm1": [1416.7], "n_imaginary": [1], "saddle": ["yes"],
    })
    markup = agent08_views.saddle_table_html(sample)
    heads = re.findall(r"<th style='text-align:left'>([^<]*)</th>", markup.split("<tbody>")[0])
    assert heads == ["Saddle point", "Image", "Relative energy [kcal/mol]", "Largest force [eV/Å]", "Stationary",
                     "Lowest frequency [cm⁻¹]", "Second frequency [cm⁻¹]", "Imaginary modes"]
    cells = re.findall(r"<td style='text-align:left'>([^<]*)</td>", markup)
    assert cells == ["yes", "0", "0.00", "0.0000", "yes", "-1002.6050", "1416.7000", "1"]
    trial = pd.DataFrame({"path": ["a"], "image": [0], "largest_force": [0.0294], "imaginary_modes": [0], "saddle": ["no"]})
    heads = re.findall(r"<th style='text-align:left'>([^<]*)</th>", agent08_views.saddle_table_html(trial).split("<tbody>")[0])
    assert heads == ["Saddle point", "Image", "Largest force [eV/Å]", "Imaginary modes"]


def test_saddle_view_shows_energy_relative_to_image_0_in_kcal_per_mol():
    """The educator's call of 29 Nov: relative energies in kcal/mol, image 0 of each path at 0.00.

    The learner's table keeps its energies in eV; only the view converts."""

    pd = pytest.importorskip("pandas")
    table = pd.DataFrame({
        "path": ["a", "a", "a", "b", "b"], "image": [2, 0, 1, 0, 1],
        "energy_eV": [-10.0, -10.5, -10.2, -3.0, -2.9], "fmax_eV_per_A": [0.001, 0.0, 0.3, 0.0, 0.1],
        "saddle": ["yes", "no", "no", "no", "yes"],
    })
    before = table.copy()
    markup = agent08_views.saddle_table_html(table)
    rows = [re.findall(r"<td style='text-align:left'>([^<]*)</td>", r) for r in re.split(r"<tr[ >]", markup)[1:]]
    energies = [r[2] for r in rows if r]
    assert energies == ["0.00", "6.92", "11.53", "0.00", "2.31"]  # 0.3 eV and 0.5 eV, 0.1 eV, x 23.0605
    assert table.equals(before)
    kcal = pd.DataFrame({"path": ["a", "a"], "image": [0, 1], "energy_kcal_mol": [1.0, 3.5], "saddle": ["no", "yes"]})
    assert "<td style='text-align:left'>2.50</td>" in agent08_views.saddle_table_html(kcal)


def test_saddle_view_sorts_the_images_of_each_path_and_counts_the_yes_rows():
    pd = pytest.importorskip("pandas")
    table = pd.DataFrame(
        {"reaction": ["a"] * 3, "k": [2, 0, 1], "force": [0.3, 0.1, 0.2], "saddle": ["yes", "no", "yes"]}
    )
    markup = agent08_views.saddle_table_html(table)
    assert markup.index("0.1") < markup.index("0.2") < markup.index("0.3")
    assert "unexpected: 2 images of a are saddle points in this table" in markup
    assert agent08_views.image_column(table, "reaction") == "k"
    assert agent08_views.path_column(table, ["a", "b"]) == "reaction" and agent08_views.path_column(table, ["x"]) is None


def test_barrier_table_has_one_row_per_path_and_marks_a_path_that_is_not_converged():
    batch = FakeBatch([3, 3], [2, 2])
    energy = np.array([0.0, 0.5, 0.1, 1.0, 1.2, 0.9])
    headers, rows = agent08_views.profile_rows(batch, energy, ["a", "b"], [0.5, 0.2], [True, False])
    assert headers == ["Path", "Barrier [kcal/mol]", "Converged", ""]
    assert rows == [
        ["a", "11.53", "yes", ""],
        ["b", "4.61", "no", "unexpected: the path ran out of steps, so this barrier is an estimate"],
    ]


# ---------------------------------------------------------------------------
# The check: measuring the top of a path
# ---------------------------------------------------------------------------


def _parabola(places):
    """One atom on a line; E = -(x - 1)^2 eV, so the top is at x = 1 Å."""

    positions = [np.array([[x, 0.0, 0.0]]) for x in places]
    energy = np.array([-((x - 1.0) ** 2) for x in places])
    forces = [np.array([[2.0 * (x - 1.0), 0.0, 0.0]]) for x in places]  # F = -dE/dx
    return positions, energy, forces


def test_top_on_the_saddle_is_at_distance_zero():
    top = agent08_check.path_top(*_parabola([0.0, 0.5, 1.0, 1.5, 2.0]))
    assert top["image"] == 2 and top["force"] == 0.0
    assert top["distance"] == pytest.approx(0.0, abs=1e-6) and top["below"] == pytest.approx(0.0, abs=1e-6)


def test_top_that_stopped_short_is_measured_against_the_fitted_path():
    top = agent08_check.path_top(*_parabola([0.0, 0.4, 0.8, 1.2001, 1.6, 2.0]))
    assert top["image"] == 2 and top["force"] == pytest.approx(0.4)
    assert top["distance"] == pytest.approx(0.2, abs=0.01)
    assert top["below"] == pytest.approx(0.04 * 23.0605, rel=0.02)


# ---------------------------------------------------------------------------
# The check: messages
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_batches(monkeypatch):
    monkeypatch.setattr(agent08_check, "_is_batch", lambda value: isinstance(value, FakeBatch))


def _paths_ns(images=(5, 5), **fields):
    reactants = [np.zeros((2, 3)), np.zeros((3, 3))]
    products = [np.ones((2, 3)), np.ones((3, 3))]
    blocks = []
    for count, a, b in zip(images, reactants, products):
        blocks += [a + (b - a) * k / (count - 1) for k in range(count)]
    positions = np.concatenate(blocks)
    n_nodes = len(positions)
    full = {"energy": _Sized((sum(images), 1)), "forces": _Sized((n_nodes, 3)), "velocities": _Sized((n_nodes, 3))}
    full.update(fields)
    paths = FakeBatch(list(images), [2, 3], positions, **{k: v for k, v in full.items() if v is not None})
    return {
        "paths": paths,
        "reaction_names": ["a", "b"],
        "reactants": [_Ends(r) for r in reactants],
        "products": [_Ends(p) for p in products],
        "neb_settings": {"num_images": 5, "fmax": 0.05, "regular_fmax": 0.2, "n_steps": 100},
    }


class _Sized:
    def __init__(self, shape):
        self.shape = shape

    def numel(self):
        return int(np.prod(self.shape))


class _Ends:
    def __init__(self, positions):
        self.positions = positions

    def __len__(self):
        return len(self.positions)


def test_paths_contract_passes_a_straight_line_with_its_fields(fake_batches):
    assert agent08_check._check_paths(_paths_ns(), {}) == ([], [])


def test_paths_messages(fake_batches):
    ns = _paths_ns()
    ns["paths"] = [1, 2]
    assert agent08_check._check_paths(ns, {})[0] == ["paths is list; it should be one Batch"]

    ns = _paths_ns(velocities=None)
    assert agent08_check._check_paths(ns, {})[0] == [
        "paths has no velocities; interpolate_paths drops energy, forces and velocities, "
        "and the NEB run reads all three. Attach them to paths"
    ]

    ns = _paths_ns(images=(3, 5))
    assert agent08_check._check_paths(ns, {})[0] == ["a has 3 images; neb_settings asks for 5, both ends included"]

    ns = _paths_ns()
    ns["reaction_names"] = ["a", "b", "c"]
    assert agent08_check._check_paths(ns, {})[0] == ["paths holds 2 paths; the 3 reactions give 3, all in one Batch"]

    ns = _paths_ns()
    ns["products"][1].positions = ns["products"][1].positions + 0.25
    (line,) = agent08_check._check_paths(ns, {})[0]
    assert line.startswith("the last image of b is not the product the loader gave (largest difference 0.250 Å)")
    assert line.endswith("build the path without aligning them again")

    ns = _paths_ns(forces=_Sized((7, 3)))
    assert agent08_check._check_paths(ns, {})[0] == ["paths.forces has shape (7, 3); one row per atom gives (25, 3)"]


class FakeModel:
    """Returns the energies and forces it was built with, as Toolkit models do."""

    def __init__(self, energy, forces):
        self.energy, self.forces = np.asarray(energy, dtype=float), np.asarray(forces, dtype=float)

    def __call__(self, batch):
        return {"energy": self.energy.reshape(-1, 1), "forces": self.forces}


_GOOD_LOG = [(0, 0, 1, 1.0), (0, 1, 1, 2.0), (1, 0, 2, 0.04), (1, 1, 1, 0.5), (2, 0, 2, 0.04), (2, 1, 2, 0.03)]
_ENERGY = np.array([-10.0, -9.9, -9.8, -9.9, -10.0, -5.0, -4.6, -4.0, -4.5, -4.8])


def _neb_ns(tmp_path, rows=_GOOD_LOG, **changes):
    """The merged step: two paths of five images, barriers 0.2 and 1.0 eV, both converged at 0.05 eV/Å."""

    ns = {
        "relaxed_paths": FakeBatch([5, 5], [2, 3]),
        "model": FakeModel(_ENERGY, np.zeros((25, 3))),
        "neb_log": _write_log(tmp_path / "neb_log.csv", rows),
        "reaction_names": ["a", "b"],
        "neb_settings": {"num_images": 5, "fmax": 0.05, "regular_fmax": 0.2, "n_steps": 100},
        "path_energy": _ENERGY.reshape(-1, 1),
        "barriers": np.array([0.2, 1.0]),
        "converged": np.array([True, True]),
    }
    ns.update(changes)
    return ns


def _ctx(**changes):
    ctx = {
        "groups": [5, 5],
        "neb_calls": 1,
        "neb": SimpleNamespace(climbing=object(), fmax=0.05, convergence_hook=None),
        "start": None,
    }
    ctx.update(changes)
    return ctx


def test_neb_contract_passes_and_reports_every_path(fake_batches, tmp_path):
    problems, notes = agent08_check._check_neb(_neb_ns(tmp_path), _ctx())
    assert problems == []
    assert notes == [
        "a: barrier 4.61 kcal/mol, converged at step 1 with force 0.0400 eV/Å",
        "b: barrier 23.06 kcal/mol, converged at step 2 with force 0.0300 eV/Å",
    ]


def test_a_path_that_ran_out_of_steps_passes_as_unexpected(fake_batches, tmp_path):
    """The step asks for a barrier and a converged yes or no per path, not for convergence."""

    cut_off = [(0, 0, 1, 1.0), (0, 1, 1, 2.0), (1, 0, 2, 0.04), (1, 1, 1, 0.44)]
    ns = _neb_ns(tmp_path, cut_off, converged=np.array([True, False]))
    problems, notes = agent08_check._check_neb(ns, _ctx())
    assert problems == []
    assert notes[1] == (
        "b: barrier 23.06 kcal/mol, not converged: unexpected. The path ended at step 1 with force "
        "0.4400 eV/Å, above 0.05; its barrier is an estimate"
    )
    # a stage cap ends the path as "finished"; the flag still follows the force
    capped = cut_off[:3] + [(1, 1, 2, 0.44)]
    ns = _neb_ns(tmp_path, capped)
    assert agent08_check._check_neb(ns, _ctx())[0] == [
        "converged is True for b; its last force in the log is 0.4400 eV/Å and the run stops a path at 0.05 eV/Å"
    ]


def test_neb_messages(fake_batches, tmp_path):
    ns = _neb_ns(tmp_path)
    assert agent08_check._check_neb(ns, _ctx(neb_calls=2))[0] == [
        "neb.py called NEB.run with model 2 times; one call relaxes every path in the Batch"
    ]
    assert agent08_check._check_neb(ns, _ctx(neb_calls=0, neb=None))[0] == [
        "neb.py made no NEB.run call with model; the step asks for one NEB call on the Batch of paths"
    ]
    no_climb = SimpleNamespace(climbing=None, fmax=0.05, convergence_hook=None)
    assert agent08_check._check_neb(ns, _ctx(neb=no_climb))[0] == [
        "the NEB ran without a climbing image; pass climbing=ClimbingImageConfig(...) to NEB"
    ]
    assert "relaxed_paths has paths of [5, 5] images; paths has [9, 9]" in agent08_check._check_neb(ns, _ctx(groups=[9, 9]))[0][0]
    same = [image.copy() for image in agent08_check._images(ns["relaxed_paths"])]
    assert agent08_check._check_neb(ns, _ctx(start=same))[0] == [
        "relaxed_paths equals the straight-line paths; the NEB did not move any image"
    ]
    ns["neb_log"] = tmp_path / "missing.csv"
    assert "does not exist; it is the diagnostics file of the NEB run" in agent08_check._check_neb(ns, _ctx())[0][0]
    ns["neb_log"] = 3.0
    assert agent08_check._check_neb(ns, _ctx())[0] == [
        "neb_log is float; it should be the path of the diagnostics file the NEB run wrote"
    ]


def test_barrier_messages(fake_batches, tmp_path):
    def lines(**changes):
        return agent08_check._check_neb(_neb_ns(tmp_path, **changes), _ctx())[0]

    assert lines(path_energy=np.zeros(4)) == ["path_energy has 4 values; one per image of relaxed_paths gives 10"]
    kcal = _ENERGY.reshape(-1, 1) * 23.0605
    assert lines(path_energy=kcal)[0].startswith("path_energy differs from the model's energy of the images by up to 2")
    assert lines(barriers=np.array([0.2, 1.0]) * 23.0605) == [
        "the barrier of a is 4.612; the forward barrier, the highest image between the ends minus the first image, is 0.2000 eV",
        "the barrier of b is 23.06; the forward barrier, the highest image between the ends minus the first image, is 1.0000 eV",
    ]
    assert lines(barriers=np.array([0.2])) == ["barriers has 1 values; one per path gives 2"]
    assert lines(converged=[True, False]) == [
        "converged is False for b; its last force in the log is 0.0300 eV/Å and the run stops a path at 0.05 eV/Å"
    ]


def test_a_stop_force_other_than_the_settings_is_a_note(fake_batches, tmp_path):
    """A learner who tries another stop (Fine control) still passes; the check says what it saw."""

    neb = SimpleNamespace(climbing=object(), fmax=0.1, convergence_hook=None)
    problems, notes = agent08_check._check_neb(_neb_ns(tmp_path), _ctx(neb=neb))
    assert problems == [] and notes[0] == "the run stops a path at 0.1 eV/Å; neb_settings has fmax 0.05"


def test_a_second_run_from_finished_paths_is_reported(fake_batches, tmp_path):
    first = agent08_views.neb_log_data(_write_log(tmp_path / "first.csv", _GOOD_LOG), ["a", "b"])
    ns = _neb_ns(tmp_path, [(0, 0, 2, 0.04), (0, 1, 2, 0.03)])
    problems, notes = agent08_check._check_neb(ns, _ctx(first_log=first))
    assert len(problems) == 1 and problems[0].startswith("running neb.py a second time left a log with a single step")
    assert "paths.clone()" in problems[0]
    assert notes[1].startswith("b: barrier 23.06 kcal/mol, converged at step 2")  # the notes come from the first run


def _hook_neb(*criteria):
    """An NEB given convergence_hook=...: its fmax stays at the default and is not used."""

    hook = SimpleNamespace(criteria=list(criteria))
    return SimpleNamespace(climbing=object(), fmax=0.05, convergence_hook=hook)


def _criterion(threshold, key="forces", reduce_op="norm", custom_op=None):
    return SimpleNamespace(key=key, threshold=threshold, reduce_op=reduce_op, reduce_dims=-1, custom_op=custom_op)


def test_converged_uses_the_threshold_of_a_convergence_hook(fake_batches, tmp_path):
    """NEB(convergence_hook=ConvergenceHook.from_fmax(0.1, by_group=True)) stops paths at 0.1, not at neb.fmax."""

    log = [(0, 0, 1, 1.0), (0, 1, 1, 2.0), (1, 0, 2, 0.08), (1, 1, 2, 0.3)]
    ns = _neb_ns(tmp_path, log, converged=np.array([True, False]))
    ctx = _ctx(neb=_hook_neb(_criterion(0.1)))
    assert agent08_check._check_neb(ns, ctx)[0] == []
    ns["converged"] = np.array([False, True])
    assert agent08_check._check_neb(ns, ctx)[0] == [
        "converged is False for a; its last force in the log is 0.0800 eV/Å and the run stops a path at 0.1 eV/Å",
        "converged is True for b; its last force in the log is 0.3000 eV/Å and the run stops a path at 0.1 eV/Å",
    ]


def test_a_stop_rule_the_check_cannot_read_fails_with_one_line(fake_batches, tmp_path):
    """A wrong converged cannot pass unseen behind a hook the log cannot be compared with."""

    for neb in (_hook_neb(_criterion(0.1), _criterion(1e-6, key="energy_change")), _hook_neb(_criterion(0.1, reduce_op="max"))):
        assert agent08_check._run_threshold(neb) is None
        problems, notes = agent08_check._check_neb(_neb_ns(tmp_path), _ctx(neb=neb))
        assert problems == [
            "the check cannot read the force at which this NEB stops a path, so it cannot test converged; "
            "pass fmax=neb_settings['fmax'] to NEB"
        ]
        assert notes[0] == "a stopped at step 1 with force 0.0400 eV/Å"


def test_run_threshold_reads_a_real_convergence_hook():
    pytest.importorskip("nvalchemi")
    from nvalchemi.dynamics import ConvergenceHook

    neb = SimpleNamespace(fmax=0.05, convergence_hook=ConvergenceHook.from_fmax(0.1, by_group=True))
    assert agent08_check._run_threshold(neb) == 0.1
    assert agent08_check._run_threshold(SimpleNamespace(fmax=0.02, convergence_hook=None)) == 0.02


def test_verdict_column_is_the_one_named_saddle():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"stationary": ["yes", "no"], "saddle": ["no", "no"], "n_imaginary": [0, 1], "f": [0.1, 0.2]})
    assert agent08_check.saddle_answers(frame) == ("saddle", [False, False])
    assert agent08_check.saddle_answers(frame.rename(columns={"saddle": "verdict"})) == ("verdict", [False, False])
    assert agent08_check.saddle_answers(pd.DataFrame({"is_saddle": [True, False]})) == ("is_saddle", [True, False])
    assert agent08_check.saddle_answers(pd.DataFrame({"n_imaginary": [0, 1]})) is None  # 0 and 1 are counts


def _saddle_ns(answers, **columns):
    """Two paths of five one-atom images on the parabola; the top of each is image 2."""

    pd = pytest.importorskip("pandas")
    positions, energy, forces = _parabola([0.0, 0.5, 1.0, 1.5, 2.0])
    batch = FakeBatch([5, 5], [1, 1], np.concatenate(positions * 2))
    table = {"path": ["a"] * 5 + ["b"] * 5, "image": list(range(5)) * 2, "force": [0.5] * 10,
             "n_imaginary": [0, 0, 1, 0, 0] * 2, "saddle": answers}
    table.update(columns)
    return {
        "relaxed_paths": batch,
        "model": FakeModel(np.concatenate([energy, energy]), np.concatenate(forces * 2)),
        "reaction_names": ["a", "b"],
        "saddle_table": pd.DataFrame({k: v for k, v in table.items() if v is not None}),
    }


_TOPS = ["no", "no", "yes", "no", "no"] * 2


def test_saddle_contract_passes_and_reports_the_top_of_every_path(fake_batches):
    problems, notes = agent08_check._check_saddle(_saddle_ns(_TOPS), {})
    assert problems == []
    assert notes == [
        f"{name}: highest image 2, your answer yes, largest force 0.0000 eV/Å; the top of the fitted "
        "path is 0.00 Å along the path from it and 0.000 kcal/mol higher"
        for name in ("a", "b")
    ]


def test_a_no_for_the_top_image_passes_as_unexpected(fake_batches):
    """A yes or a no for the top image passes alike; the note carries the numbers and the word."""

    problems, notes = agent08_check._check_saddle(_saddle_ns(["no"] * 10), {})
    assert problems == [] and "your answer no" in notes[0]
    assert notes[0].endswith("kcal/mol higher. Unexpected: the top image of a converged path is usually a saddle point.")


def test_a_yes_is_held_to_a_force_limit_of_its_own(fake_batches):
    """The limit is the check's number, measured with a fresh model call, whatever the NEB stopped at."""

    assert agent08_check.SADDLE_FORCE_TOLERANCE == 0.005
    slope = ["no", "yes", "yes", "no", "no"] + _TOPS[5:]  # image 1 sits on the slope of the parabola
    line, not_top = agent08_check._check_saddle(_saddle_ns(slope, n_imaginary=[0, 1, 1, 0, 0] * 2), {})[0]
    assert line.startswith("a, image 1: the table says yes, and the largest force on an atom there is ")
    assert line.endswith("here at or below 0.005 eV/Å whatever force the NEB stopped at")
    assert not_top.startswith("a, image 1: the table says yes, and the image is not higher in energy")


def test_a_yes_must_be_a_top_of_its_path_with_forces_near_zero(fake_batches):
    """A force-only verdict gives a yes to images that sit in the minima. The step asks for both tests;
    the path holds the curvature: a saddle is higher than both neighbours."""

    ns = _saddle_ns(_TOPS)
    flat = ns["model"]
    energy = np.asarray(flat.energy, dtype=float).copy()
    energy[1] = energy[0]  # image 1 of path a in the reactant's well: no force along the line, not a top
    ns["model"] = FakeModel(energy, flat.forces)
    ns["relaxed_paths"].positions[1] = ns["relaxed_paths"].positions[0]
    answers = ["no", "yes", "yes", "no", "no"] + _TOPS[5:]
    ns["saddle_table"]["saddle"] = answers
    problems = agent08_check._check_saddle(ns, {})[0]
    assert "a, image 1: the table says yes, and the image is not higher in energy than both its neighbours on the path; " \
        "a saddle point on a path is a top: the images on both sides are lower" in problems


def test_a_yes_fails_when_the_tables_own_count_of_imaginary_modes_is_not_one(fake_batches):
    def lines(counts, name="n_imaginary"):
        return agent08_check._check_saddle(_saddle_ns(_TOPS, **{name: counts}), {})[0]

    assert lines([0, 0, 1, 0, 0] * 2) == []
    assert lines([0, 0, 2, 0, 0] + [0, 0, 1, 0, 0]) == [
        "a, image 2: the table says yes, and its column n_imaginary gives 2 imaginary modes; "
        "a saddle point has exactly one imaginary frequency"
    ]
    assert len(agent08_check._check_saddle(_saddle_ns(_TOPS, n_imaginary=None, **{"imaginary modes": [0] * 10}), {})[0]) == 2
    assert lines([0] * 10, name="lowest_imaginary_freq") == []  # a frequency, not a count: not read
    assert agent08_check.imaginary_count_column(__import__("pandas").DataFrame({"n_imag": [1], "x": [0.1]})) == "n_imag"


def _rigid_and_soft_hessian(masses):
    """A 3-atom Hessian: stiff in the vibrations, negative along the rigid rotations (a structure off its minimum)."""

    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [-0.3, 1.1, 0.4]])
    w = np.repeat(np.sqrt(masses), 3)
    r = positions - (masses[:, None] * positions).sum(0) / masses.sum()
    rot = np.stack([np.cross(np.broadcast_to(e, (3, 3)), r).reshape(-1) * w for e in np.eye(3)], axis=1)
    q, _ = np.linalg.qr(rot)
    hm = 2.0 * np.eye(9) - 3.0 * q @ q.T  # eigenvalues +2 (vibrations, translations) and -1 (rotations)
    return positions, hm * np.outer(w, w)


def test_projected_frequencies_drop_the_rigid_rotations():
    masses = np.array([14.0, 1.0, 1.0])
    positions, hessian = _rigid_and_soft_hessian(masses)
    raw = np.linalg.eigvalsh(hessian / np.outer(np.repeat(np.sqrt(masses), 3), np.repeat(np.sqrt(masses), 3)))
    assert int((raw < 0).sum()) == 3  # unprojected: the three rotations look imaginary
    f = agent08_check.projected_frequencies(hessian, positions, masses)
    assert len(f) == 3 and int((f < -agent08_check.IMAGINARY_MAYBE).sum()) == 0
    assert np.allclose(f, np.sqrt(2.0) * agent08_check.CM_PER_SQRT_EV_A2_AMU)


class _HessianModel(FakeModel):
    def compute_hessian(self, batch):  # the check takes the frequencies from image_frequencies, patched below
        raise AssertionError("not called")


def _recount_ns(counts, freqs, monkeypatch):
    ns = _saddle_ns(_TOPS, n_imaginary=counts)
    ns["model"] = _HessianModel(ns["model"].energy, ns["model"].forces)
    monkeypatch.setattr(agent08_check, "image_frequencies", lambda model, batch: freqs)
    return ns


def test_the_check_recounts_the_imaginary_modes_of_every_image(fake_batches, monkeypatch):
    """A table that gives 3 imaginary modes where the projected Hessian gives 1 is told so."""

    one, none = np.array([-500.0, 300.0]), np.array([200.0, 300.0])
    freqs = [none, none, one, one, none] * 2
    ns = _recount_ns([0, 0, 1, 1, 0] * 2, freqs, monkeypatch)
    assert agent08_check._check_saddle(ns, {})[0] == []
    ns = _recount_ns([0, 0, 1, 3, 0] + [0, 0, 1, 3, 0], freqs, monkeypatch)
    assert agent08_check._check_saddle(ns, {})[0] == [
        "the column n_imaginary differs from the check's count of imaginary modes at 2 of 10 images, first at a, "
        "image 3: 3 in the table, 1 in the check, which projects the rigid translations and rotations out of the "
        "model's Hessian before it counts"
    ]
    # a mode between -50 and -10 cm^-1 may be counted either way
    soft = [none, np.array([-30.0, 300.0]), one, none, none] * 2
    for counts in ([0, 0, 1, 0, 0] * 2, [0, 1, 1, 0, 0] * 2):
        assert agent08_check._check_saddle(_recount_ns(counts, soft, monkeypatch), {})[0] == []


def test_a_model_without_a_hessian_gives_a_note_not_a_failure(fake_batches, monkeypatch):
    ns = _recount_ns([0, 0, 1, 0, 0] * 2, "ValueError: no second derivatives", monkeypatch)
    problems, notes = agent08_check._check_saddle(ns, {})
    assert problems == [] and notes[-1] == (
        "the check could not take the model's Hessian (ValueError: no second derivatives), "
        "so it did not recount the imaginary modes"
    )


NO_COUNT = (
    "saddle_table has no column with the count of imaginary modes of each image; add one of whole numbers "
    'with "imaginary" in its name: a saddle point has exactly one imaginary frequency, and the check reads that count'
)


def test_a_table_without_a_count_of_imaginary_modes_fails_with_one_line(fake_batches):
    """A table with no count column must not skip the curvature test."""

    assert agent08_check._check_saddle(_saddle_ns(_TOPS, n_imaginary=None), {})[0] == [NO_COUNT]
    as_float = agent08_check._check_saddle(_saddle_ns(_TOPS, n_imaginary=[0.0, 0.0, 1.0, 0.0, 0.0] * 2), {})[0]
    assert as_float == [NO_COUNT]  # a count is whole numbers
    assert agent08_check._check_saddle(_saddle_ns(_TOPS), {})[0] == []


def test_saddle_messages(fake_batches):
    def lines(answers=_TOPS, **columns):
        return agent08_check._check_saddle(_saddle_ns(answers, **columns), {})[0]

    assert lines(["yes"] + _TOPS[1:]) == [
        "a: the table says yes for the first image, an end of the path; the ends are relaxed minima, "
        "so the answer for an end is no"
    ]
    assert lines(answers=None) == ["saddle_table has no column of yes or no; the step asks for a yes or no for every image"]
    assert lines(force=None, n_imaginary=None) == [
        "saddle_table holds no numbers behind the answers; the step asks for them", NO_COUNT
    ]
    assert lines(force=None, n_imaginary=[0, 0, 1, 0, 0] * 2) == []  # a count is a number too
    ns = _saddle_ns(_TOPS)
    ns["saddle_table"] = ns["saddle_table"].iloc[:4]
    assert agent08_check._check_saddle(ns, {})[0] == ["saddle_table has 4 rows; one per image of relaxed_paths gives 10"]


def test_the_table_must_name_the_path_and_the_image_of_every_row(fake_batches):
    """"Read one path from end to end" needs both columns."""

    def lines(**columns):
        return agent08_check._check_saddle(_saddle_ns(_TOPS, **columns), {})[0]

    assert lines(path=None) == [
        "saddle_table has no column that names the path of each row; add one that holds the names in reaction_names"
    ]
    assert lines(path=[0] * 5 + [1] * 5)[0].startswith("saddle_table has no column that names the path")
    assert lines(image=None) == [
        "saddle_table has no column with the image number of each row; add one that counts the images of each path from 0"
    ]
    assert lines(image=[0, 1, 2, 3, 3] + list(range(5))) == [
        "saddle_table has no column with the image number of each row; add one that counts the images of each path from 0"
    ]
    assert lines(path=["a"] * 4 + ["b"] * 6, image=[0, 1, 2, 3, 0, 1, 2, 3, 4, 5]) == [
        "saddle_table does not list every image of a once; the path has images 0 to 4"
    ]
    assert lines(image=list(range(1, 6)) * 2) == []  # counting from 1 is read as well
    assert lines(reaction=["a"] * 5 + ["b"] * 5, path=None, image=None, k=list(range(5)) * 2) == []  # other column names


def test_rows_are_matched_by_path_and_image_when_the_table_is_sorted_differently(fake_batches):
    ns = _saddle_ns(_TOPS)
    ns["saddle_table"] = ns["saddle_table"].iloc[::-1].reset_index(drop=True)
    assert agent08_check._check_saddle(ns, {})[0] == []


# ---------------------------------------------------------------------------
# The check: running the files
# ---------------------------------------------------------------------------


@pytest.fixture
def light(tmp_path, monkeypatch):
    """Three light steps in a temporary work folder, with a setup cell that needs no model."""

    steps = {
        "one": agent08_check.Step("one.py", ("x",)),
        "two": agent08_check.Step("two.py", ("y", "z"), after=("one",)),
    }
    monkeypatch.setattr(agent08_check, "STEPS", steps)
    monkeypatch.setattr(agent08_check, "SETUP_CELL", f"from pathlib import Path\nwork_dir = Path({str(tmp_path)!r})\nprint('setup')")
    monkeypatch.setattr(
        agent08_check,
        "CHECKS",
        {"one": lambda ns, ctx: ([], []), "two": lambda ns, ctx: (["y is small"] if ns["y"] < 2 else [], ["y was read"])},
    )
    monkeypatch.setattr(agent08_check, "_WatchNEB", lambda: _NoWatch())
    return tmp_path


class _NoWatch:
    runs: list = []

    def on(self, model):
        return []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None


def _main(step):
    return agent08_check.main(["agent08", "check", step])


def test_ok_line_and_notes(light, capsys):
    (light / "one.py").write_text("x = 1\nprint('from the file')")
    (light / "two.py").write_text("y = x + 1\nz = 0")
    assert _main("two") == 0
    out = capsys.readouterr().out.splitlines()
    assert out == ["two: note: y was read", "two: OK (2 names)"]  # the files' prints go to stderr


def test_problem_lines_fail_the_step(light, capsys):
    (light / "one.py").write_text("x = 0")
    (light / "two.py").write_text("y = x + 1\nz = 0")
    assert _main("two") == 1
    assert capsys.readouterr().out.splitlines() == ["two: note: y was read", "two: y is small"]


def test_missing_files_and_names(light, capsys):
    assert _main("one") == 1
    assert capsys.readouterr().out.strip() == f"one: the step file one.py is missing in {light}"
    assert _main("two") == 1
    assert capsys.readouterr().out.strip() == f"two: the earlier step file one.py is missing in {light}"
    (light / "one.py").write_text("x = 1")
    (light / "two.py").write_text("y = 5")
    assert _main("two") == 1
    assert capsys.readouterr().out.strip() == "two: z is missing; the step asks for it"


def test_a_failing_file_is_reported_in_one_line(light, capsys):
    (light / "one.py").write_text("raise RuntimeError('first line\\nsecond line')")
    assert _main("one") == 1
    assert capsys.readouterr().out.strip() == "one: running one.py failed: RuntimeError: first line"
    (light / "two.py").write_text("y = z = 2")
    assert _main("two") == 1
    assert capsys.readouterr().out.strip() == "two: an earlier file failed: one.py: RuntimeError: first line"
    (light / "one.py").write_text("x = undefined_name + 1")
    assert _main("one") == 1
    assert capsys.readouterr().out.strip() == (
        "one: one.py uses undefined_name, which no earlier cell or file defines; define it in this file"
    )


def test_a_file_that_uses_dunder_file_is_told_to_remove_that_line(light, capsys):
    (light / "one.py").write_text("from pathlib import Path\nhere = Path(__file__).parent\nx = 1")
    assert _main("one") == 1
    assert capsys.readouterr().out.strip() == (
        "one: one.py uses __file__, which does not exist in a notebook cell; remove that line"
    )


def test_the_step_file_runs_twice(light, capsys):
    (light / "one.py").write_text("x = 1\nruns = globals().get('runs', 0) + 1\nassert runs < 2, 'not again'")
    assert _main("one") == 1
    assert capsys.readouterr().out.strip() == "one: running one.py a second time failed: AssertionError: not again"


def test_main_prints_usage_for_an_unknown_step(capsys):
    assert agent08_check.main(["agent08", "check", "nonsense"]) == 2
    assert agent08_check.main(["agent08"]) == 2
    assert "usage: python -m helpers.agent08 check <paths|neb|saddle|vacancy_hop>" in capsys.readouterr().err


def test_check_accepts_names_paths_and_numbers():
    for spelled, expected in (("2", "neb"), ("neb", "neb"), ("neb.py", "neb"), ("agent08_work/saddle.py", "saddle"), ("3", "saddle")):
        assert agent08_check.resolve_step(spelled) == expected
    assert agent08_check.resolve_step("4") == "vacancy_hop" and agent08_check.resolve_step("5") == "5"
    assert agent08_check.resolve_step("barriers") == agent08_check.resolve_step("barriers.py") == "neb"  # the merged step


def test_every_printed_line_is_in_one_place():
    """The lines a learner can see: LINES in the check, LABELS in the views, MESSAGES in the helper."""

    source = (Path(agent08_check.__file__)).read_text()
    body = source[source.index("# Small tools") :]
    assert "problems.append(f\"" not in body and "return [f\"{" not in body.replace('return [f"{step}: "', "").replace('return [f"{step}: {line}"', "")
    assert {"unexpected", "none", "several"} <= set(agent08_views.LABELS["profiles"]) | set(agent08_views.LABELS["saddle"])
    assert set(agent08.MESSAGES) == {"ends_not_relaxed", "unknown_reaction"}


def test_neb_watch_counts_runs_and_puts_the_class_back():
    pytest.importorskip("nvalchemi")
    from nvalchemi.dynamics.mep import NEB

    before = NEB.run
    assert "run" not in NEB.__dict__
    with agent08_check._WatchNEB() as watch:
        assert NEB.run is not before and watch.runs == []
        mine, other = object(), object()
        watch.runs += [SimpleNamespace(model=mine), SimpleNamespace(model=other), SimpleNamespace(model=mine)]
        assert len(watch.on(mine)) == 2  # a pre-pass on another model is not counted
    assert NEB.run is before and "run" not in NEB.__dict__


def test_the_checks_own_setup_run_prints_nothing(monkeypatch, capsys):
    """The loader's lines and the session lines are for the notebook; a check run does not repeat them."""

    monkeypatch.setattr(agent08_check, "SETUP_CELL", "print('loader line')\nwork_dir = '/nonexistent-agent08'")
    agent08_check.check_step("paths")
    captured = capsys.readouterr()
    assert "loader line" not in captured.out and "loader line" not in captured.err


def test_a_setup_cell_that_fails_is_one_line(monkeypatch, capsys):
    """A setup cell that fails gives one line, with no traceback."""

    monkeypatch.setattr(agent08_check, "SETUP_CELL", "raise RuntimeError('the model file is missing: /x/model.pt')")
    assert agent08_check.main(["agent08", "check", "paths"]) == 1
    assert capsys.readouterr().out.strip() == (
        "paths: the notebook's setup cell failed: RuntimeError: the model file is missing: /x/model.pt"
    )


# ---------------------------------------------------------------------------
# Section 4: a barrier in a material (the copper vacancy hop)
# ---------------------------------------------------------------------------

HOP_LINES = (
    "copper vacancy hop: fcc copper, 107 atoms, one vacancy; the two ends of one hop, built for this course with ASE\n"
    "note for your agent: the cell is periodic and stays fixed along the path\n"
    "note for your agent: atoms are in the same order at both ends\n"
)


def test_section_4_cells_are_the_given_text():
    texts = {c["id"]: _text(c) for c in _cells()}
    assert "4. A barrier in a material</h2>" in texts["a08-26"]
    assert texts["a08-26"].endswith(
        "We often want to study barriers in materials: they drive diffusion, ion\ntransport and how defects move. "
        "Using Toolkit, let's implement an\nexample: a copper atom hops into a neighbouring vacancy in the crystal."
    )
    assert texts["a08-27"].startswith("> ⚠️ **Limitations you should be aware of**")
    assert texts["a08-28"].startswith("#### 🧪 Try it: a vacancy hop in copper")
    assert "| data     | `helpers.load_copper_vacancy_hop()` |" in texts["a08-28"]
    assert texts["a08-29"] == "# your agent writes this step here\n# without MCP: %load agent08_work/vacancy_hop.py"


def test_copper_loader_prints_its_lines_and_gives_the_two_ends(capsys):
    reactant, product = agent08.load_copper_vacancy_hop()
    assert capsys.readouterr().out == HOP_LINES
    assert len(reactant) == len(product) == 107
    assert set(reactant.get_chemical_symbols()) == {"Cu"}
    assert reactant.get_chemical_symbols() == product.get_chemical_symbols()
    assert reactant.pbc.all() and product.pbc.all()
    assert np.allclose(reactant.cell.array, product.cell.array)
    cell = reactant.cell.array
    assert np.allclose(cell, np.diag([cell[0, 0]] * 3)) and abs(cell[0, 0] / 3 - 3.64) < 0.01  # the model's a
    moved = np.linalg.norm(reactant.positions - product.positions, axis=1)
    assert int((moved > 1.0).sum()) == 1  # one atom hops; the rest relax by a little
    assert abs(moved.max() - cell[0, 0] / 3 / np.sqrt(2)) < 0.2  # about one nearest-neighbour distance
    assert "copper vacancy hop" in agent08.load_copper_vacancy_hop.__doc__


def test_copper_ends_builder_puts_the_hop_inside_the_cell():
    reactant, product, hopper = agent08._copper_ends(3.64)
    assert len(reactant) == 107 and reactant.pbc.all()
    step = product.positions[hopper] - reactant.positions[hopper]
    assert np.isclose(np.linalg.norm(step), 3.64 / np.sqrt(2))
    assert ((product.get_scaled_positions(wrap=False) >= 0) & (product.get_scaled_positions(wrap=False) < 1)).all()


def _hop_batch(images=8, shift_last=False, energy=None):
    """One periodic path of one moving atom in a 10 Å cubic cell."""

    cell = np.eye(3) * 10.0
    blocks = []
    for k in range(images):
        bump = 0.2 * np.sin(np.pi * k / (images - 1))  # a relaxed path is not the straight line
        x = np.array([[9.5 + k * 1.0 / (images - 1), 5.0 + bump, 5.0], [2.0, 2.0, 2.0]])
        blocks.append(x)
    if shift_last:  # the last end wrapped back into the cell, as interpolate_paths keeps it
        blocks[-1] = blocks[-1] - np.array([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    energy = np.sin(np.linspace(0, np.pi, images)) * 0.5 if energy is None else energy
    return FakeBatch(
        [images], [2], np.concatenate(blocks),
        cell=np.repeat(cell[None], images, axis=0), pbc=np.ones((images, 3), bool), energy=energy.reshape(-1, 1),
    )


def test_minimum_image_path_length_ignores_a_wrapped_end():
    plain = agent08_views.hop_profile_data(_hop_batch())
    wrapped = agent08_views.hop_profile_data(_hop_batch(shift_last=True))
    assert np.allclose(plain["length"], wrapped["length"]) and 1.0 < wrapped["length"][-1] < 1.2
    assert plain["top"] in (3, 4) and np.isclose(plain["energy"][0], 0.0)
    with pytest.raises(ValueError, match="holds 2 paths"):
        agent08_views.hop_profile_data(FakeBatch([4, 4], [2, 2], cell=np.eye(3)[None].repeat(8, 0), pbc=np.ones((8, 3))))


def test_molecular_views_stay_without_a_cell():
    """The cell-aware code is for the hop only; the paths player of the molecules is unchanged."""

    markup = agent08_views.paths_player_markup(FakeBatch([5, 7], [4, 8]), ["first path", "second path"])
    assert re.search(r"&quot;cell&quot;:\s?null", markup)


def test_vacancy_hop_view_draws_the_profile_plays_the_cell_and_prints_one_line(shown, capsys):
    batch = _hop_batch()
    figure = agent08_views.build_vacancy_hop_figure(batch, 0.5)
    axis = figure.axes[0]
    assert axis.get_xlabel() == "Path length [Å]" and axis.get_ylabel() == "Energy [eV]"
    assert axis.get_title(loc="left") == "Vacancy hop in copper: barrier 0.50 eV"
    markup = agent08_views.vacancy_hop_player_markup(batch)
    assert markup.count("<iframe") == 1 and "cell_edges" in markup and re.search(r"&quot;periodic&quot;:\s?true", markup)
    agent08.visualize_vacancy_hop(batch, 0.7067)
    assert capsys.readouterr().out == "vacancy hop in copper: barrier 0.71 eV\n"
    assert len(shown) == 2


def test_vacancy_hop_view_marks_the_hopping_atom_and_the_empty_site():
    """The views show every atom in the cell box: the atoms around the hop full size, the hopping atom green,
    the empty site moving the other way."""

    reactant, product = agent08.load_copper_vacancy_hop()
    step = product.positions - reactant.positions
    images = np.concatenate([reactant.positions + step * k / 7 for k in range(8)])
    batch = FakeBatch([8], [len(reactant)], images, cell=np.repeat(reactant.cell.array[None], 8, 0), pbc=np.ones((8, 3), bool))
    data = agent08_views.hop_view_data(batch)
    frames, hop = data["frames"], data["hop"]
    assert len(data["symbols"]) == data["atom_count"] == len(reactant)
    assert data["scale"][hop] == 1.0 and 8 < int(np.sum(data["scale"] == 1.0)) < 30 and data["scale"].min() >= 0.2
    edges = data["box"]  # the twelve cell edges, centred on the hop, each as long as a cell vector
    assert edges.shape == (12, 2, 3) and np.allclose(edges.mean(axis=(0, 1)), 0.0)
    assert np.allclose(sorted(np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)), sorted(np.repeat(np.linalg.norm(reactant.cell.array, axis=1), 4)))
    assert np.allclose(data["vacancy"][0], frames[-1, hop]) and np.allclose(data["vacancy"][-1], frames[0, hop])
    assert frames[-1, hop, 0] - frames[0, hop, 0] > 2.4  # the hop runs across the screen
    markup = agent08_views.vacancy_hop_player_markup(batch)
    assert markup.count("<iframe") == 1 and markup.count("AlchemiViewer.mountStructure(") == 2
    assert agent08_views.HOP_GREEN in markup and "initial" in markup and "final" in markup
    assert markup.count("&quot;atom_scale&quot;") == 3 and not re.search(r"cell_edges&quot;:\s?\[\]", markup)


class _HopModel:
    """Energies by image: a hump of 0.5 eV in the middle of the path."""

    def __call__(self, batch):
        n = len(batch.num_nodes_per_graph)
        return {"energy": np.sin(np.linspace(0, np.pi, n)) * 0.5, "forces": np.zeros((int(np.sum(batch.num_nodes_per_graph)), 3))}


def _hop_ns(monkeypatch, barrier=None, **batch_kw):
    from ase import Atoms

    batch = _hop_batch(**batch_kw)
    images = agent08_views.path_images(batch)[0]
    ends = []
    for image in (images[0], images[-1]):
        ends.append(Atoms("CuCu", positions=image.positions, cell=np.eye(3) * 10.0, pbc=True))
    monkeypatch.setattr(agent08, "load_copper_vacancy_hop", lambda: (ends[0], ends[1]))
    want = float(np.sin(np.linspace(0, np.pi, 8))[1:-1].max() * 0.5)
    ns = {"hop_path": batch, "hop_barrier": want if barrier is None else barrier,
          "neb_settings": {"num_images": 8, "fmax": 0.003, "regular_fmax": 0.03, "n_steps": 600}}
    ctx = {"any_neb_calls": 1, "any_neb": SimpleNamespace(model=_HopModel(), climbing=object())}
    return ns, ctx


def test_vacancy_hop_contract_passes_and_reports_the_barrier(fake_batches, monkeypatch):
    ns, ctx = _hop_ns(monkeypatch)
    problems, notes = agent08_check._check_vacancy_hop(ns, ctx)
    assert problems == [] and len(notes) == 1 and notes[0].startswith("barrier 0.4")


def test_vacancy_hop_messages(fake_batches, monkeypatch):
    ns, ctx = _hop_ns(monkeypatch, barrier=0.9)
    assert any(line.startswith("hop_barrier is 0.9") for line in agent08_check._check_vacancy_hop(ns, ctx)[0])
    ns, ctx = _hop_ns(monkeypatch)
    ns["hop_path"] = "a list"
    assert agent08_check._check_vacancy_hop(ns, ctx)[0] == [agent08_check.LINES["hop_type"].format(type="str")]
    ns, ctx = _hop_ns(monkeypatch)
    ctx["any_neb_calls"] = 0
    assert agent08_check.LINES["hop_no_neb"] in agent08_check._check_vacancy_hop(ns, ctx)[0]
    ns, ctx = _hop_ns(monkeypatch)
    ctx["any_neb"].climbing = None
    assert agent08_check.LINES["hop_no_climbing"] in agent08_check._check_vacancy_hop(ns, ctx)[0]
    ns, ctx = _hop_ns(monkeypatch)
    ns["hop_path"].pbc = np.zeros((8, 3), bool)
    assert any(line.startswith("hop_path has pbc") for line in agent08_check._check_vacancy_hop(ns, ctx)[0])


def test_vacancy_hop_sample_uses_the_lessons_names():
    code = (_NOTEBOOK_DIR.parent / "solutions" / "agent-08" / "vacancy_hop.py").read_text()
    for name in ("helpers.load_copper_vacancy_hop()", 'MACEWrapper.from_checkpoint("medium-mpa-0"', "enable_cueq",
                 "torch.float32", 'neb_settings["num_images"]', 'neb_settings["fmax"]', 'neb_settings["regular_fmax"]',
                 "hop_path =", "hop_barrier ="):
        assert name in code, name



def test_explore_more_has_four_boxes_with_their_links():
    """The educator's row of 29 Nov: four boxes in one style, each with its own link."""

    text = next(_text(c) for c in _cells() if c["id"] == "a08-24")
    links = re.findall(r'<a href="([^"]+)">([^<]+)</a>', text)
    assert [title for _, title in links] == [
        "A better first path", "Other optimizers and force rules", "Hessians without the matrix", "Reaction paths guide",
    ]
    assert links[0][0] == "https://nvidia.github.io/nvalchemi-toolkit/userguide/dynamics_mep.html#building-the-initial-path"
    assert links[1][0] == "https://nvidia.github.io/nvalchemi-toolkit/examples/advanced/11_batched_neb.html"
    assert links[3][0] == "https://nvidia.github.io/nvalchemi-toolkit/userguide/dynamics_mep.html"
    assert "Initial paths, NEB methods, NEB by hand with hooks, and periodic paths." in text
    assert text.count('<div style="flex: 1 1 190px;') == 4 and text.count("explore-workflows-light.svg") == 4


def test_energy_tolerance_follows_float32_steps():
    """0.005 eV for small molecules; corannulene's -21 000 eV total energy gets eight float32 steps (0.0156 eV)."""

    small, _, large = agent08_check.energy_tolerance([-1540.0, -7274.0, -21000.0])
    assert small == agent08_check.ENERGY_TOLERANCE
    assert np.isclose(large, 8 * 0.001953125) and large > 0.0098  # the largest difference seen between two calls


def test_saddle_view_highlights_the_yes_row_of_each_path():
    """The educator's call of 29 Nov: the yes row has a light green background and bold text; nothing else changes."""

    pd = pytest.importorskip("pandas")
    table = pd.DataFrame({
        "path": ["a", "a", "b", "b"], "image": [0, 1, 0, 1], "fmax_eV_per_A": [0.3, 0.001, 0.002, 0.4],
        "saddle": ["no", "yes", "yes", "no"],
    })
    markup = agent08_views.saddle_table_html(table)
    marked = "<tr style='background:rgba(118,185,0,0.12);font-weight:bold'>"
    assert markup.count(marked) == 2
    rows = re.findall(r"(<tr[^>]*>)<td style='text-align:left'>(yes|no)</td>", markup)
    assert [(opening == marked, answer) for opening, answer in rows] == [
        (False, "no"), (True, "yes"), (True, "yes"), (False, "no"),
    ]
