# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pytest
import torch

_NOTEBOOK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_NOTEBOOK_DIR))

import IPython.display as ipy_display
from ase import Atoms
from helpers import agent05
from nvalchemi.data import AtomicData, Batch


@pytest.fixture(scope="module")
def pairs():
    return agent05.load_pair_scans()


def _molecule_batch(count=None):
    atoms = agent05.load_small_molecules()[:count]
    return Batch.from_data_list([AtomicData.from_atoms(a) for a in atoms])


def test_default_molecules_fit_the_model_card():
    molecules = agent05.load_small_molecules()
    assert [m.info["name"] for m in molecules] == ["ethanol", "acetate", "aspirin", "paracetamol", "caffeine"]
    allowed = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"}
    assert sum(len(m) for m in molecules) == 81
    for molecule in molecules:
        assert len(molecule) <= 30
        assert -2 <= molecule.info["charge"] <= 2
        assert set(molecule.get_chemical_symbols()) <= allowed
    assert molecules[1].info["charge"] == -1


def test_session_shows_the_agent_guide_once_and_three_lesson_lines(monkeypatch, capsys):
    lesson = [
        "notebook    notebooks/alchemi-agent-05-guest-model.ipynb",
        "helpers     from helpers import agent05 as helpers",
        "work in     notebooks/agent05_work/",
    ]
    guide = (_NOTEBOOK_DIR / "AGENT-GUIDE.md").read_text(encoding="utf-8")
    shown = []
    monkeypatch.setattr(ipy_display, "display", lambda obj: shown.append(obj))
    # a script or the step check: the guide as plain text, no display
    monkeypatch.setattr(agent05, "_in_kernel", lambda: False)
    agent05.show_session()
    text = capsys.readouterr().out
    assert shown == [] and text.startswith(guide.rstrip("\n"))
    assert text.splitlines()[-3:] == lesson
    for gone in ("check with", "always", "prompt-check", "(%load)"):
        assert gone not in text
    # a notebook kernel: the guide rendered once, only the lesson lines printed
    monkeypatch.setattr(agent05, "_in_kernel", lambda: True)
    agent05.show_session()
    assert len(shown) == 1 and shown[0].data == guide
    assert capsys.readouterr().out.splitlines() == lesson
    # every step name is its file name without .py
    assert all(spec["file"] == step + ".py" for step, spec in agent05._STEPS.items())


def test_result_helpers_live_in_visualize_and_old_names_are_gone():
    from helpers.visualize import agent05 as views

    names = [n for n in views.__all__]
    assert all(n.startswith("visualize_") for n in names)
    assert sorted(n for n in dir(views) if not n.startswith("_")) == sorted(names)  # a listing shows only these
    for name in names:
        assert getattr(agent05, name) is getattr(views, name)
        assert getattr(views, name).__doc__
    for old in ("check_wrapped_model", "plot_interaction_curves", "show_relaxed_forces", "plot_timestep_scan", "show_proton_hop"):
        assert not hasattr(agent05, old) and not hasattr(views, old)
    # the parked views of steps that left the lesson are neither here nor re-exported
    for parked in ("visualize_timestep_scan", "visualize_proton_hop"):
        assert not hasattr(agent05, parked) and not hasattr(views, parked)


def test_pair_scans_match_stored_energies(pairs):
    structures, labels, energy = pairs
    assert len(structures) == 90 and all(isinstance(a, Atoms) for a in structures)
    assert len(labels) == 30
    assert tuple(energy.shape) == (90, 1)
    assert all(label["idx_a"] == label["idx_ab"] + 1 for label in labels)
    assert {a.info["charge"] for a in structures} == {0, -1}
    assert min(len(a) for a in structures) == 4 and max(len(a) for a in structures) == 25


def test_loaders_print_what_they_hold_and_the_notes(capsys):
    assert not hasattr(agent05, "load_molecules")
    agent05.load_pair_scans()
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        'load_pair_scans: the three molecular pairs of "Made to order" at ten separations, each point as AB, '
        "A and B; 90 structures of 4 to 25 atoms; NCI Atlas (J. Řezáč and contributors, CC BY 4.0); with the "
        "composed model's energies on them",
        'note for your agent: the total charge of each structure is in atoms.info["charge"] (0 or -1); '
        "keep it when you build the batch",
        "note for your agent: keep the loader's order; scan_labels and composed_energy follow it",
    ]
    agent05.load_small_molecules()
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "load_small_molecules: ethanol, acetate, aspirin, paracetamol and caffeine; 5 molecules of 7 to 24 "
        "atoms; built with RDKit from SMILES strings",
        'note for your agent: acetate has a total charge of -1; each molecule\'s charge is in atoms.info["charge"]',
        "note for your agent: AceFF 2.0 was trained on molecules of up to 30 atoms",
    ]


def test_pairs_check_needs_scan_batch_in_order_with_charges(pairs):
    structures, labels, composed = pairs
    ns = {"scan_structures": structures, "scan_labels": labels, "composed_energy": composed, "aceff_energy": composed.clone()}
    assert agent05._problems("aceff_pairs", {**ns, "scan_batch": agent05._scan_batch(structures)}) == ([], [])
    assert "scan_batch is missing" in agent05._problems("aceff_pairs", ns)[0][0]
    # another order
    shuffled = agent05._scan_batch(structures[1:] + structures[:1])
    assert "order" in agent05._problems("aceff_pairs", {**ns, "scan_batch": shuffled})[0][0]
    # charges lost
    neutral = []
    for atoms in structures:
        copy = atoms.copy()
        copy.info["charge"] = 0
        neutral.append(copy)
    assert "total charge" in agent05._problems("aceff_pairs", {**ns, "scan_batch": agent05._scan_batch(neutral)})[0][0]
    # fewer structures
    assert "90 structures" in agent05._problems("aceff_pairs", {**ns, "scan_batch": agent05._scan_batch(structures[:60])})[0][0]
    # a list instead of a Batch
    assert "should be a Batch" in agent05._problems("aceff_pairs", {**ns, "scan_batch": structures})[0][0]


def test_pairs_check_passes_flags_and_marks_unexpected(pairs):
    structures, labels, composed = pairs
    ns = {"scan_structures": structures, "scan_labels": labels, "composed_energy": composed, "scan_batch": agent05._scan_batch(structures)}
    # a copy of the composed energies is on the expected relation: no problem, no note
    assert agent05._problems("aceff_pairs", {**ns, "aceff_energy": composed.clone()}) == ([], [])
    # missing name, wrong shape, not finite: one plain line each
    assert "aceff_energy is missing" in agent05._problems("aceff_pairs", ns)[0][0]
    wrong_shape = agent05._problems("aceff_pairs", {**ns, "aceff_energy": composed.flatten()})[0]
    assert "shape (90, 1)" in wrong_shape[0]
    nan = composed.clone()
    nan[3] = float("nan")
    assert "finite" in agent05._problems("aceff_pairs", {**ns, "aceff_energy": nan})[0][0]
    # energies in the wrong unit are "unexpected" and still pass
    problems, notes = agent05._problems("aceff_pairs", {**ns, "aceff_energy": composed * 23.06})
    assert problems == [] and notes and notes[0].startswith("unexpected:")


def test_relax_check_passes_and_flags():
    batch = _molecule_batch()
    ns = {"relaxed_batch": batch, "force_threshold": 0.05, "relaxed_max_force": torch.full((5,), 0.04)}
    assert agent05._problems("aceff_relax", ns) == ([], [])
    # "below" is strictly below, with no allowance: just under passes, equal and just over fail
    ns["relaxed_max_force"] = torch.full((5,), 0.04997, dtype=torch.float64)
    assert agent05._problems("aceff_relax", ns) == ([], [])
    for value in (0.05, 0.05004, 0.0502):
        ns["relaxed_max_force"] = torch.full((5,), value, dtype=torch.float64)
        problems = agent05._problems("aceff_relax", ns)[0]
        assert len(problems) == 1 and "not below it" in problems[0]
    # a float32 value equal to the threshold as typed sits a little above it, and fails
    ns["relaxed_max_force"] = torch.full((5,), 0.05, dtype=torch.float32)
    assert len(agent05._problems("aceff_relax", ns)[0]) == 1
    # one molecule above the threshold is named, with its value
    ns["relaxed_max_force"] = torch.tensor([0.04, 0.04, 0.2, 0.04, 0.04])
    problem = agent05._problems("aceff_relax", ns)[0][0]
    assert "aspirin (0.2000)" in problem and "not below it" in problem
    # one number instead of one value per molecule
    ns["relaxed_max_force"] = torch.tensor(0.04)
    assert "one value for each molecule" in agent05._problems("aceff_relax", ns)[0][0]
    # a smaller set than the default is the learner's choice: no problem, no note
    short = _molecule_batch(3)
    ns = {"relaxed_batch": short, "force_threshold": 0.05, "relaxed_max_force": torch.full((3,), 0.04)}
    assert agent05._problems("aceff_relax", ns) == ([], [])
    # molecules the file built that did not reach relaxed_batch are "unexpected" and still pass
    for start in (agent05.load_small_molecules(), _molecule_batch()):
        problems, notes = agent05._problems("aceff_relax", {**ns, "molecules": start})
        assert problems == [] and len(notes) == 1
        assert notes[0].startswith("unexpected:") and "molecules holds 5" in notes[0] and "so 2 did not reach" in notes[0]
    # only names the step's own file created count when the check records them
    assert agent05._problems("aceff_relax", {**ns, "earlier": _molecule_batch(), "_step_names": {"relaxed_batch"}})[1] == []
    # missing names
    assert len(agent05._problems("aceff_relax", {})[0]) == 3


def test_relax_check_notes_a_molecule_above_the_training_size():
    from ase import Atoms

    big = Atoms("C19H30O2", positions=[[1.5 * i, 0.0, 0.0] for i in range(51)])
    big.info["charge"] = 0
    batch = Batch.from_data_list([AtomicData.from_atoms(a) for a in [big, agent05.load_small_molecules()[0]]])
    ns = {"relaxed_batch": batch, "force_threshold": 0.05, "relaxed_max_force": torch.full((2,), 0.04)}
    problems, notes = agent05._problems("aceff_relax", ns)
    assert problems == [] and len(notes) == 1
    assert notes[0].startswith("note: C19H30O2 (51 atoms) is larger than the 30 atoms")
    assert notes[0].endswith("(the step still passes)")


def test_force_values_print_on_their_side_of_the_threshold():
    # four decimals when they already read on the right side; more when four would show the threshold
    assert agent05._force_text(0.0487, 0.05) == "0.0487"
    assert agent05._force_text(0.04997, 0.05) == "0.04997"
    assert agent05._force_text(0.05004, 0.05) == "0.05004"
    assert agent05._force_text(0.049999, 0.05) == "0.049999"
    assert agent05._force_text(0.05, 0.05) == "0.0500"
    assert agent05._below(0.04997, 0.05) and not agent05._below(0.05, 0.05) and not agent05._below(0.05004, 0.05)


def test_forces_view_says_yes_only_strictly_below(monkeypatch, capsys):
    shown = []
    monkeypatch.setattr(ipy_display, "display", lambda obj: shown.append(obj))
    values = torch.tensor([0.0487, 0.04997, 0.05, 0.05004, 0.0325], dtype=torch.float64)
    agent05.visualize_relaxed_forces(_molecule_batch(), values, 0.05)
    table = shown[0].data
    assert table.iloc[:, 2].tolist() == ["0.0487", "0.04997", "0.0500", "0.05004", "0.0325"]
    assert table.iloc[:, 4].tolist() == ["yes", "yes", "no", "no", "yes"]
    assert table.iloc[:, 0].tolist() == ["ethanol", "acetate", "aspirin", "paracetamol", "caffeine"]
    assert capsys.readouterr().out.splitlines()[-1] == (
        "largest force per molecule [eV/Å]: ethanol 0.0487, acetate 0.04997, aspirin 0.0500, "
        "paracetamol 0.05004, caffeine 0.0325; threshold 0.05 eV/Å; 3 of 5 below the threshold"
    )


def test_a_file_that_uses_file_gets_the_notebook_cell_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(agent05, "WORK_DIR", tmp_path)
    (tmp_path / "aceff_wrapper.py").write_text("from pathlib import Path\nhere = Path(__file__).parent\n")
    assert agent05._check("aceff_wrapper") == 1
    out = capsys.readouterr().out
    assert (
        "problem: aceff_wrapper: aceff_wrapper.py uses __file__, which does not exist in a notebook cell; "
        "remove that line"
    ) in out
    assert "define it" not in out and "Traceback" not in out


def test_threshold_word_is_shared_by_the_view_and_the_check():
    from helpers.visualize import agent05 as views

    assert agent05._THRESHOLD_WORD == views._THRESHOLD_WORD == "below"
    assert views._VIEW_WORDS["forces_heads"][-1] == f"{agent05._THRESHOLD_WORD} the threshold"
    assert f"should be {agent05._THRESHOLD_WORD} force_threshold" in agent05._WORDS["above_threshold"]


def test_parked_loaders_and_views_still_work(monkeypatch):
    from helpers import _agent05_parked as parked

    # the timestep and proton-hop pieces left this notebook; their helpers are kept unchanged
    aspirin = agent05.load_aspirin()
    assert len(aspirin) == 21 and aspirin.info["charge"] == 0
    malonaldehyde = agent05.load_malonaldehyde()
    hydrogen, oxygen = malonaldehyde.info["hop_pair"]
    assert malonaldehyde.get_chemical_symbols()[hydrogen] == "H"
    assert malonaldehyde.get_chemical_symbols()[oxygen] == "O"
    shown = []
    monkeypatch.setattr(ipy_display, "display", lambda obj: shown.append(obj))
    steps = torch.arange(0, 101, 20)
    energy = torch.zeros(len(steps), 3)
    energy[:, 2] = torch.tensor([0.0, 1.0, float("nan"), float("nan"), float("nan"), float("nan")])
    parked.visualize_timestep_scan(torch.tensor([0.5, 1.0, 4.0]), steps, energy)
    parked.visualize_proton_hop(None, torch.full((10, 4), 1.2), torch.linspace(0.9, 2.2, 30), torch.zeros(30))
    assert len(shown) == 2


def test_parked_checks_report_missing_and_wrong_names():
    good = {"replica_dt": torch.tensor([0.5, 1.0]), "saved_step": torch.arange(5), "total_energy": torch.zeros(5, 2)}
    assert agent05._parked_problems("timestep_scan", dict(good)) == []
    missing = {k: v for k, v in good.items() if k != "total_energy"}
    assert any("total_energy" in line for line in agent05._parked_problems("timestep_scan", missing))
    assert any("total_energy" in line for line in agent05._parked_problems("timestep_scan", {**good, "total_energy": torch.zeros(2, 5)}))
    assert agent05._parked_problems("aceff_check", {"aceff_energy": torch.zeros(90, 1), "aceff_max_force": 0.03}) == []
    assert any("aceff_energy" in line for line in agent05._parked_problems("aceff_check", {"aceff_energy": torch.zeros(90), "aceff_max_force": 0.03}))
    assert list(agent05._PARKED_STEPS) == ["aceff_check", "timestep_scan", "proton_hop"]


def test_views_run(pairs, monkeypatch, capsys):
    shown = []
    monkeypatch.setattr(ipy_display, "display", lambda obj: shown.append(obj))
    _, labels, composed = pairs
    capsys.readouterr()
    shifted = composed.clone()
    shifted[[label["idx_ab"] for label in labels]] += 0.01  # each interaction energy moves by 0.01 eV
    agent05.visualize_interaction_curves(labels, composed=composed, wrapped=shifted)
    assert capsys.readouterr().out.splitlines() == [
        "AceFF 2.0 (wrapped), green, against AIMNet2 + Coulomb + D3, grey, over the 30 scan points: "
        "RMSE 0.23 kcal/mol"
    ]
    agent05.visualize_relaxed_forces(_molecule_batch(), torch.full((5,), 0.04), 0.05)
    assert len(shown) == 2
    with pytest.raises(ValueError):
        agent05.visualize_relaxed_forces(_molecule_batch(), torch.tensor(0.04), 0.05)


def test_step_names_and_usage():
    assert list(agent05._STEPS) == ["aceff_wrapper", "aceff_pairs", "aceff_relax"]
    assert agent05._check("not_a_step") == 2


def test_configure_tutorial_silences_the_torchmdnet_checkpoint_notice_in_kernel_order():
    """Setup cell order: configure_tutorial, then torchmdnet loads AceFF; its "Old-format checkpoint" notice must not print.

    A fresh interpreter, because Toolkit's models.base puts a "once" rule for every UserWarning in
    front of earlier filters when it is first imported.
    """

    import subprocess

    pytest.importorskip("torchmdnet.models.model")
    code = (
        "import warnings\n"
        "from helpers import agent05 as helpers\n"
        "helpers.configure_tutorial()\n"
        "import torchmdnet.models.model\n"
        "import nvalchemi.models.base\n"
        "warnings.warn_explicit(\"Old-format checkpoint detected ('check_errors' found in hyper_parameters). x\",\n"
        "                       UserWarning, 'model.py', 312, module='torchmdnet.models.model')\n"
        "warnings.warn_explicit('another notice', UserWarning, 'model.py', 1, module='torchmdnet.models.model')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=_NOTEBOOK_DIR, capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr
    assert "Old-format checkpoint" not in result.stderr
    assert "another notice" in result.stderr  # the filter is narrow: other notices still print


def test_configure_tutorial_drops_the_hub_token_notice_and_keeps_other_hub_lines():
    """The Hub sends "You are sending unauthenticated requests to the HF Hub" with the first download;
    huggingface_hub logs it on the logger huggingface_hub.utils._http. Only that line is dropped."""

    import logging

    logger = logging.getLogger("huggingface_hub.utils._http")
    before = list(logger.filters)  # an earlier test may have run configure_tutorial already
    logger.filters[:] = [rule for rule in before if not isinstance(rule, agent05._HubTokenNotice)]
    start = len(logger.filters)
    seen = []

    class Collect(logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())

    handler = Collect()
    logger.addHandler(handler)
    try:
        agent05.configure_tutorial()
        agent05.configure_tutorial()  # a second call adds no second filter
        assert len(logger.filters) == start + 1
        logger.warning(
            "Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN "
            "to enable higher rate limits and faster downloads."
        )
        logger.warning("Warning: this repository moved")
        logger.error("You are sending unauthenticated requests to the HF Hub and the download failed")
    finally:
        logger.removeHandler(handler)
        logger.filters[:] = before
    assert seen == [
        "Warning: this repository moved",
        "You are sending unauthenticated requests to the HF Hub and the download failed",
    ]


def test_wrapped_model_view_prints_outputs_shapes_units_and_device(monkeypatch, capsys):
    """A stand-in model with the wrapper's interface: the view builds its own batch of the 90
    structures and prints one line with what the model returns."""

    from types import SimpleNamespace

    class StandIn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.model_config = SimpleNamespace(active_outputs={"energy", "forces"})

        def forward(self, data):
            return {"energy": torch.zeros(data.num_graphs, 1), "forces": torch.zeros(data.num_nodes, 3)}

    shown = []
    monkeypatch.setattr(ipy_display, "display", lambda obj: shown.append(obj))
    capsys.readouterr()
    agent05.visualize_wrapped_model_outputs(StandIn())
    assert len(shown) == 1
    assert capsys.readouterr().out.splitlines() == [
        "wrapper outputs: energy, forces; energy (90, 1) eV; forces (1140, 3) eV/Å; device cpu"
    ]


_STEPS_IN_NOTEBOOK = [
    # (solution cell, results cell, helper call in the results cell, analysis cell)
    ("agent05-cand-7", "agent05-cand-8", "helpers.visualize_wrapped_model_outputs(aceff_model)", "agent05-new-1"),
    (
        "agent05-cand-11",
        "agent05-cand-12",
        "helpers.visualize_interaction_curves(scan_labels, composed=composed_energy, wrapped=aceff_energy)",
        "agent05-new-4",
    ),
    (
        "agent05-cand-14",
        "agent05-cand-15",
        "helpers.visualize_relaxed_forces(relaxed_batch, relaxed_max_force, force_threshold)",
        "agent05-new-6",
    ),
]


@pytest.mark.parametrize(
    "path",
    ["alchemi-agent-05-guest-model.ipynb", "executed/alchemi-agent-05-guest-model.executed.ipynb"],
)
def test_each_step_runs_solution_results_request_analysis(path):
    """Each step: solution cell, results cell pre-filled with the helper call, the request line,
    the analysis cell; the learner notebook has no outputs and no placeholder comment."""

    import json

    cells = json.loads((_NOTEBOOK_DIR / path).read_text(encoding="utf-8"))["cells"]
    ids = [cell["id"] for cell in cells]
    by_id = {cell["id"]: cell for cell in cells}
    learner = "executed" not in path
    for solution, results, call, analysis in _STEPS_IN_NOTEBOOK:
        start = ids.index(solution)
        assert ids[start : start + 4] == [solution, results, f"{solution}-ask", analysis]
        cell = by_id[results]
        assert cell["cell_type"] == "code" and "".join(cell["source"]) == call
        assert "placeholder" not in "".join(cell["source"])
        assert "".join(by_id[f"{solution}-ask"]["source"]) == "🔍 Ask your agent to analyze the results."
        if learner:
            assert cell["outputs"] == []
            assert "".join(by_id[analysis]["source"]) == (
                "*Your agent writes its analysis here. Without MCP, paste it from the chat.*"
            )
