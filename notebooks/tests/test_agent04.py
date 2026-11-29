# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent 04 tests: the saved default, the matrix Coulomb term, the check lines and the samples.

The light tests need no GPU. The sample tests run every step check on the sample
solutions and on each deliberately broken variant; they load AIMNet2 and are
skipped unless ``ALCHEMI_RUN_SAMPLES=1`` (GPU or CPU, a few minutes).
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

_NOTEBOOK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_NOTEBOOK_DIR))

from helpers import agent04, agent04_check

SOLUTIONS = _NOTEBOOK_DIR.parent / "solutions" / "agent-04"
README = _NOTEBOOK_DIR / "data" / "agent04" / "README.md"


# ---------------------------------------------------------------------------
# The saved default
# ---------------------------------------------------------------------------


def test_saved_default_is_the_documented_file():
    digest = hashlib.sha256(agent04.DEFAULT_DIPEPTIDE.read_bytes()).hexdigest()
    assert digest in README.read_text()


def test_saved_default_holds_139_neutral_starts_of_22_atoms(capsys):
    frames = agent04.load_dipeptide_grid()
    assert len(frames) == 139
    assert {len(f) for f in frames} == {22}
    assert {int(f.info["charge"]) for f in frames} == {0}
    assert set(frames[0].get_chemical_symbols()) == {"H", "C", "N", "O"}
    assert capsys.readouterr().out.splitlines() == [
        "load_dipeptide_grid: 139 starting conformers of alanine dipeptide, 22 atoms each, on a 12 by 12 grid of "
        "the backbone angles phi and psi (5 starts with clashing atoms dropped); built with RDKit and ASE",
        "note for your agent: keep the loader's order in relaxed_conformers and conformer_energy; the map pairs "
        "each start with its end by index",
    ]


def test_saved_default_equals_a_fresh_build():
    saved = agent04.load_dipeptide_grid()
    built, total = agent04.build_dipeptide_grid(12)
    assert total == 144 and len(built) == len(saved)
    for a, b in zip(saved, built):
        assert (a.info["phi"], a.info["psi"]) == (b.info["phi"], b.info["psi"])
        assert np.allclose(a.positions, b.positions, atol=1e-5)


def test_saved_default_has_no_clash_and_every_angle_on_the_grid():
    frames = agent04.load_dipeptide_grid()
    assert min(agent04._min_distance(f) for f in frames) >= 0.7
    grid = {-180.0 + 30.0 * k for k in range(12)}
    assert {f.info["phi"] for f in frames} <= grid and {f.info["psi"] for f in frames} <= grid


def test_other_grid_sizes_are_built(capsys):
    frames = agent04.load_dipeptide_grid(4)
    assert 0 < len(frames) <= 16
    out = capsys.readouterr().out
    assert f"load_dipeptide_grid: {len(frames)} starting conformers" in out and "on a 4 by 4 grid" in out
    assert f"({16 - len(frames)} starts with clashing atoms dropped)" in out


def test_scan_loader_prints_the_data_line_and_the_notes(capsys):
    atoms, labels = agent04.load_nci_scans()
    assert len(atoms) == 90 and len(labels) == 30
    assert capsys.readouterr().out.splitlines() == [
        "load_nci_scans: three molecular pairs at ten separations, each point as the pair AB and the molecules "
        "A and B; 90 structures of 4 to 25 atoms; NCI Atlas (J. Řezáč and contributors, CC BY 4.0)",
        'note for your agent: the total charge of each structure (0 or -1) is in atoms.info["charge"]; keep it '
        "when you build the batch",
        "note for your agent: keep the loader's order; scan_labels points into it by index",
        "note for your agent: the reference interaction energies are in scan_labels[i]['ref_ccsd_t_cbs'], kcal/mol",
    ]
    charges = {int(a.info["charge"]) for a in atoms}
    assert charges == {0, -1}
    assert all(atoms[l["idx_ab"]].info["charge"] in (0, -1) for l in labels)


def test_ncia_loader_prints_the_data_line_and_the_notes(capsys):
    assert len(agent04.load_ncia()) == 615
    assert capsys.readouterr().out.splitlines() == [
        "load_ncia: the 205 pairs of the NCIA250 set that this AIMNet2 checkpoint covers, each as AB, A and B; "
        "615 structures; NCI Atlas (J. Řezáč and contributors, CC BY 4.0)",
        'note for your agent: the total charge of each structure is in atoms.info["charge"]; keep it when you '
        "build the batch",
        "note for your agent: keep the loader's order; the reference energies follow it",
    ]


def test_show_helpers_print_the_quantities_the_analysis_asks_for():
    from helpers import agent04_plots as ap

    pair = ["a"] * 2 + ["b"] * 2
    data = {
        "pair": pair,
        "reference": np.zeros(4),
        "lines": {"base": np.array([1.0, 3.0, 4.0, 4.0]), "d3": np.array([0.5, 0.5, 1.0, 3.0])},
        "mae": {"base": 3.0, "d3": 1.25},
    }
    assert ap.curves_summary(data) == (
        "mean absolute error against the reference, kcal/mol, over the 4 scan points and, in brackets, per pair "
        "(a, b): base 3.00 (2.00, 4.00); d3 (bare MLIP with D3, added by the helper) 1.25 (0.50, 2.00)"
    )
    energy = np.array([-1.0, -1.0 + 0.5 / ap.KCAL_PER_EV, -1.0 - 0.25 / ap.KCAL_PER_EV])
    assert ap.conformers_summary({"lowest": 2, "energy": energy}) == (
        "energy of the highest relaxed conformer above the lowest: 0.75 kcal/mol"
    )
    ethanol = {"largest_force": {"network": 4.4423, "d3": 4.4533, "coulomb": 0.795, "all": 0.7847},
               "oh_relaxed": {"network": 1.04460, "all": 0.95770}}
    assert ap.ethanol_summary(ethanol) == (
        "ethanol, largest force on an atom, eV/Å: bare MLIP 4.44, with D3 4.45, with electrostatics 0.80, "
        "with both 0.78; O-H after relaxing, Å: bare MLIP 1.045, with both 0.958"
    )


def test_course_checks_load_the_data_without_printing(capsys):
    agent04._nci_scans()
    agent04._dipeptide_grid()
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# The matrix Coulomb term
# ---------------------------------------------------------------------------


def test_coulomb_term_reads_the_matrix_list():
    term = agent04.DirectCoulombAdapter()
    config = term.model_config.neighbor_config
    assert config.format.value == "matrix" and config.cutoff == 15.0 and config.half_list is False
    assert term.model_config.required_inputs == {"partial_charges"}


def test_coulomb_pairs_from_a_matrix_equal_the_brute_force_sum():
    torch = pytest.importorskip("torch")
    from nvalchemi.data import AtomicData, Batch

    positions = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 2.0, 0.0], [30.0, 0.0, 0.0]], dtype=torch.float32)
    charges = torch.tensor([0.4, -0.3, 0.1, 0.2], dtype=torch.float32)
    data = AtomicData(positions=positions, atomic_numbers=torch.tensor([1, 8, 1, 1]))
    batch = Batch.from_data_list([data])
    batch.__dict__["partial_charges"] = charges.reshape(-1, 1)  # what AIMNet2 would leave for the Coulomb term
    # the neighbor matrix the pipeline would build: every atom with the others within 15 A, padded with n_atoms
    n = 4
    near = [[j for j in range(n) if j != i and float((positions[i] - positions[j]).norm()) <= 15.0] for i in range(n)]
    width = max(len(row) for row in near)
    matrix = torch.tensor([row + [n] * (width - len(row)) for row in near], dtype=torch.int32)
    batch.__dict__["neighbor_matrix"] = matrix
    batch.__dict__["num_neighbors"] = torch.tensor([len(row) for row in near], dtype=torch.int32)
    term = agent04.DirectCoulombAdapter()
    inputs = term.adapt_input(batch)
    assert inputs["neighbor_pairs"].shape[1] == 2
    energy = term.native(**inputs)
    expected = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            r = float((positions[i] - positions[j]).norm())
            if r <= 15.0:
                expected += agent04._CourseDirectCoulombAdapter(15.0).native.coulomb_constant * float(charges[i] * charges[j]) / r
    assert float(energy.sum()) == pytest.approx(expected, rel=1e-4)


# ---------------------------------------------------------------------------
# The check lines
# ---------------------------------------------------------------------------


def test_every_line_has_its_fields_and_no_forbidden_punctuation():
    for key, line in agent04_check.LINES.items():
        assert "—" not in line and "·" not in line, key
        fields = set(re.findall(r"{(\w+)", line))
        assert fields <= {"step", "n", "file", "folder", "error", "name", "shape", "got", "k", "cutoff", "floor", "term", "mae",
                          "gap", "no_d3", "composed", "base", "threshold", "steps"}, (key, fields)


def test_coulomb_floor_is_the_fine_control_example_range():
    assert agent04_check.MIN_COULOMB_RANGE == 12.0


def test_relax_settings_hold_the_force_threshold():
    settings = agent04.relax_settings()
    assert set(settings) == {"fmax"} and settings["fmax"] == agent04.RELAX_FMAX
    assert 0.0 < settings["fmax"] <= 0.05  # eV/Å
    assert "relax_settings" in agent04.__all__


def test_conformer_sample_takes_the_threshold_from_the_helper():
    assert 'helpers.relax_settings()["fmax"]' in (SOLUTIONS / "conformers.py").read_text()


def test_unexpected_lines_say_the_step_still_passes():
    for key in ("unexpected_order", "unexpected_composed", "unexpected_higher", "unexpected_force"):
        assert "unexpected" in agent04_check.LINES[key] and "still passes" in agent04_check.LINES[key]


def test_missing_file_line_names_the_file_and_folder(tmp_path):
    line = agent04_check.check_step("compose_build", work_dir=tmp_path)[0]
    assert line == agent04_check.LINES["file_missing"].format(step="compose_build", file="compose_build.py", folder=tmp_path)


def test_a_file_that_uses_dunder_file_is_told_to_remove_that_line(tmp_path):
    (tmp_path / "compose_build.py").write_text("from pathlib import Path\nhere = Path(__file__).parent\n")
    lines = agent04_check.check_step("compose_build", work_dir=tmp_path)
    assert lines == [
        "compose_build: compose_build.py uses __file__, which does not exist in a notebook cell; remove that line"
    ], lines


def test_other_undefined_names_still_report_the_error(tmp_path):
    (tmp_path / "compose_build.py").write_text("x = undefined_name\n")
    lines = agent04_check.check_step("compose_build", work_dir=tmp_path)
    assert lines == ["compose_build: compose_build.py stops with NameError: name 'undefined_name' is not defined"], lines


def test_error_lines_say_unexpected_not_wrong():
    for key in ("scan_error", "ncia_error"):
        assert "unexpected" in agent04_check.LINES[key] and "wrong" not in agent04_check.LINES[key]
    assert not [key for key, line in agent04_check.LINES.items() if "wrong" in line]


def test_session_prints_the_guide_without_a_kernel_and_the_three_lesson_lines(capsys, monkeypatch):
    from IPython import display as ipy_display

    shown = []
    monkeypatch.setattr(ipy_display, "display", lambda obj: shown.append(obj))
    agent04.show_session()
    guide = (_NOTEBOOK_DIR / "AGENT-GUIDE.md").read_text()
    out = capsys.readouterr().out
    assert shown == [] and out.startswith(guide) and out.count(guide) == 1
    assert out.splitlines()[-3:] == [
        "notebook    notebooks/alchemi-agent-04-made-to-order.ipynb",
        "helpers     from helpers import agent04 as helpers",
        "work in     notebooks/agent04_work/",
    ]
    assert "check with" not in out and "prompt-check" not in out


def test_session_in_a_kernel_shows_the_guide_once_rendered(capsys, monkeypatch):
    import IPython
    from IPython import display as ipy_display

    shown = []
    monkeypatch.setattr(ipy_display, "display", lambda obj: shown.append(obj))
    monkeypatch.setattr(IPython, "get_ipython", lambda: type("Shell", (), {"kernel": object()})())
    agent04.show_session()
    guide = (_NOTEBOOK_DIR / "AGENT-GUIDE.md").read_text()
    out = capsys.readouterr().out
    assert len(shown) == 1 and shown[0].data == guide
    assert guide not in out and out.splitlines() == [
        "notebook    notebooks/alchemi-agent-04-made-to-order.ipynb",
        "helpers     from helpers import agent04 as helpers",
        "work in     notebooks/agent04_work/",
    ]

def test_result_helpers_are_visualize_names_reexported():
    from helpers.visualize import agent04 as visualize

    for name in visualize.__all__:
        assert name.startswith("visualize_") and name in agent04.__all__
        assert getattr(agent04, name) is getattr(visualize, name)
        assert "Prints" in getattr(visualize, name).__doc__
    for old in ("plot_interaction_curves", "plot_ncia_accuracy", "show_single_molecule_check", "show_conformers"):
        assert not hasattr(agent04, old)


def test_notebook_has_no_show_row_no_done_when_and_one_results_cell_per_step():
    import json

    nb = json.loads((_NOTEBOOK_DIR / "alchemi-agent-04-made-to-order.ipynb").read_text())
    text = "".join("".join(c["source"]) for c in nb["cells"])
    assert "Done when" not in text and "| show" not in text and "Ask your agent to analyse" not in text
    assert "show_session" not in text and "AGENT-GUIDE" not in text
    assert "placeholder for agentic output" not in text
    ids = [c["id"] for c in nb["cells"]]
    cells = {c["id"]: c for c in nb["cells"]}
    line = "🔍 Ask your agent to analyze the results."
    analysis = "*Your agent writes its analysis here. Without MCP, paste it from the chat.*"
    steps = (
        ("l03-7", "l03-8", "l03-new-2", ["helpers.visualize_interaction_curves(scan_labels, base=base_energy)"]),
        ("l03-d3-code", "l03-d3-results", "l03-d3-analysis", [
            "helpers.visualize_interaction_curves(scan_labels, base=base_energy, d3=d3_energy)"]),
        ("l03-10", "l03-11", "l03-new-4", [
            "helpers.visualize_interaction_curves(scan_labels, base=base_energy, d3=d3_energy, composed=composed_energy)",
            "helpers.visualize_ncia_accuracy(ncia_energy)"]),
        ("l03-19", "l03-20", "l03-new-7", [
            "helpers.visualize_interaction_curves(scan_labels, base=base_energy, d3=d3_energy, composed=composed_energy, no_d3=no_d3_energy)"]),
        ("l03-24", "l03-25", "l03-new-9", [
            "helpers.visualize_conformers(conformer_batch, relaxed_conformers, conformer_energy)"]),
    )
    for solution, result, answer, calls in steps:
        k = ids.index(solution)
        assert ids[k + 1] == result and ids[k + 2] == f"{solution}-ask", ids[k:k + 3]
        assert cells[result]["cell_type"] == "code" and not cells[result]["outputs"]
        assert "".join(cells[result]["source"]).splitlines() == calls
        assert cells[f"{solution}-ask"]["cell_type"] == "markdown" and "".join(cells[f"{solution}-ask"]["source"]) == line
        # the analysis cell follows the request; only a callout cell may sit between them
        a = ids.index(answer)
        assert a > k + 2 and "".join(cells[answer]["source"]) == analysis
        assert all("".join(cells[x]["source"]).startswith(">") for x in ids[k + 3:a])


def test_scan_player_shows_the_three_pairs_at_ten_separations(monkeypatch, capsys):
    from IPython import display as ipy_display

    from helpers import module02
    from helpers.visualize import agent04 as visualize

    shown, grouped = [], {}
    monkeypatch.setattr(ipy_display, "display", lambda obj: shown.append(obj))
    real = module02.nci_scan_player_data
    monkeypatch.setattr(module02, "nci_scan_player_data", lambda *a: grouped.setdefault("out", real(*a)))
    structures, labels = agent04._nci_scans()
    agent04.visualize_scan_structures(structures, labels)
    trajectories, sizes, scales = grouped["out"]
    assert sorted(trajectories) == sorted({l["system_name"] for l in labels})
    assert all(len(frames) == 10 for frames in trajectories.values()) and len(scales) == 10
    # drawn by the course three.js viewer: one player, three cards named after the pairs, light theme
    assert len(shown) == 1 and "<iframe" in shown[0].data
    document = __import__("html").unescape(shown[0].data)
    assert "AlchemiViewer.mountPlayer" in document and "3Dmol" not in document
    assert all(name in document for name in trajectories) and '"theme":"light"' in document
    # the closest contact of each pair is read out under its card, ten values per pair
    contacts = __import__("json").loads(document.split("var data=", 1)[1].split(",root=", 1)[0])
    assert len(contacts) == 3 and all(len(rows) == 10 for rows in contacts)
    assert all(abs(rows[k][1]) < 1e-9 for rows in contacts for k in [min(range(10), key=lambda i: abs(scales[i] - 1.0))])
    assert "d_min" in document and "margin:14px 0 4px" in shown[0].data
    # and the dashed line between the two closest atoms: one atom pair per scan point for every pair
    assert document.count('"contact_pairs":') == 3
    assert capsys.readouterr().out == ""
    assert agent04.visualize_scan_structures is visualize.visualize_scan_structures


def test_load_cell_shows_the_scan_player():
    import json

    nb = json.loads((_NOTEBOOK_DIR / "alchemi-agent-04-made-to-order.ipynb").read_text())
    cell = next(c for c in nb["cells"] if c["id"] == "l03-new-1")
    assert "".join(cell["source"]).splitlines() == [
        "# Load the molecule pairs of this lesson and print what they are",
        "scan_structures, scan_labels = helpers.load_nci_scans()",
        "helpers.visualize_scan_structures(scan_structures, scan_labels)",
    ]


def test_every_step_name_is_its_file_name_without_py():
    for name, step in agent04_check.STEPS.items():
        assert step.file == f"{name}.py", (name, step.file)


def test_samples_exist_for_every_step():
    for step in agent04_check.STEPS.values():
        assert (SOLUTIONS / step.file).exists(), step.file
    assert (SOLUTIONS / "solutions.md").exists()


# ---------------------------------------------------------------------------
# Samples and broken variants (load AIMNet2; skipped unless ALCHEMI_RUN_SAMPLES=1)
# ---------------------------------------------------------------------------

BROKEN = {
    "compose_build__half_batch.py": ("problem", "scan_batch holds 45 structures"),
    "compose_build__charge_lost.py": ("problem", "changed the total charge of 20 of 90 structures"),
    "compose_run__short_range.py": ("problem", "range of 5 Å; use at least 12 Å"),
    "compose_run__forces_outside.py": ("problem", "outside the summed energy"),
    "no_d3__with_d3.py": ("problem", "no_d3_model still has a D3 term"),
    "no_d3__course_coo_adapter.py": ("problem", "Toolkit 0.3.0 cannot reset the neighbor list"),
    "no_d3__second_run_fails.py": ("problem", "stops when it runs a second time"),
    "no_d3__unexpected_order.py": ("note", "unexpected: the error without D3"),
    "no_d3__bare_model.py": ("problem", "no_d3_model has no electrostatics term"),
    "conformers__not_relaxed.py": ("problem", "no atom moved between conformer_batch and relaxed_conformers"),
    "conformers__missing_start.py": ("problem", "the batches hold 10 conformers; the loader gives 139"),
    "conformers__few_steps.py": ("problem", f"conformers still have a force above {agent04.RELAX_FMAX:g} eV/Å"),
}

run_samples = pytest.mark.skipif(os.environ.get("ALCHEMI_RUN_SAMPLES") != "1", reason="set ALCHEMI_RUN_SAMPLES=1 to run the model checks")


def _work_folder(tmp_path: Path, variant: str | None = None) -> Path:
    for name in agent04_check.STEPS.values():
        shutil.copy(SOLUTIONS / name.file, tmp_path / name.file)
    if variant:
        step = variant.split("__")[0]
        shutil.copy(SOLUTIONS / "broken" / variant, tmp_path / agent04_check.STEPS[step].file)
    return tmp_path


@run_samples
@pytest.mark.parametrize("step", list(agent04_check.STEPS))
def test_each_check_passes_on_its_sample(step, tmp_path):
    lines = agent04_check.check_step(step, work_dir=_work_folder(tmp_path))
    assert lines[0] == agent04_check.LINES["ok"].format(step=step, n=len(agent04_check.STEPS[step].names)), lines
    assert not [l for l in lines[1:] if "unexpected" in l], lines


@run_samples
@pytest.mark.parametrize("variant", list(BROKEN))
def test_each_check_flags_its_broken_variant(variant, tmp_path):
    kind, expected = BROKEN[variant]
    step = variant.split("__")[0]
    lines = agent04_check.check_step(step, work_dir=_work_folder(tmp_path, variant))
    text = "\n".join(lines)
    assert expected in text, lines
    if kind == "problem":
        assert ": OK (" not in lines[0], lines
    else:
        assert ": OK (" in lines[0], lines  # unexpected, and the step still passes


@run_samples
def test_fine_control_example_passes_its_check(tmp_path):
    """The Fine control example of the lesson, "a 12 Å cutoff for the coulomb term", passes ``compose_run``."""
    work = _work_folder(tmp_path)
    shutil.copy(SOLUTIONS / "fine_control" / "compose_run__cutoff_12.py", work / "compose_run.py")
    lines = agent04_check.check_step("compose_run", work_dir=work)
    assert lines == [agent04_check.LINES["ok"].format(step="compose_run", n=3)], lines

