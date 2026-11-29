# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wording of Agent 03, Ready-made: every line the check, a loader or a view prints (``MESSAGES``)
and the words on the figures (``LABELS``). Used by ``agent03``, ``agent03_check`` and
``visualize.agent03``."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Every line the check or a view prints for the learner (or raises at them), in one
# place. The code fills the {placeholders}. A line that starts with "unexpected:" is
# a note: the check prints it and the step still passes.
# ---------------------------------------------------------------------------
MESSAGES = {
    # --- the session and the loaders ---------------------------------------------------
    "session": (
        "  notebook    {notebook}\n"
        "  helpers     from helpers import agent03 as helpers\n"
        "  work in     notebooks/agent03_work/"
    ),
    "load_crystals_n": "load_crystals: n should be at least 1; found {n}",
    "load_crystals_line": (
        "load_crystals: {n} crystals of {smallest} to {largest} atoms, {total:,} atoms in all: metals, "
        "semiconductors and salts built with ASE from published lattice constants, every atom rattled "
        "by 0.1 Å"
    ),
    "load_crystals_notes": (
        "note for your agent: these crystals use float32; a model must use the same precision\n"
        "note for your agent: before you time a run, make one warm-up run, so that kernel compilation is "
        "not counted"
    ),
    "load_copper_crystal_line": (
        "load_copper_crystal: fcc copper, 64 atoms, built with ASE from its lattice constant; every atom "
        "on its lattice site, so it needs no relaxation"
    ),
    # --- the plain line each view prints under its figure or table, for the agent to read ---
    "grid_line": (
        "start_max_force of {n} crystals: smallest {lo:.3g}, median {med:.3g}, largest {hi:.4g} eV/Å"
    ),
    "histograms_line": (
        "{below} of {n} crystals at or below force_threshold ({threshold:g} eV/Å); largest force "
        "at the start {start:.4g} eV/Å, after the relaxation {relaxed:.4g} eV/Å"
    ),
    "speedup_line": (
        "batched {batched:.3g} s; one by one {one:.3g} s, projected from {k} crystals to {n}; "
        "the batch is {ratio:.1f} times faster"
    ),
    "temperature_line": (
        "start_temperature of {n} crystals: mean {mean:.1f} K, standard deviation {std:.3g} K, "
        "from {lo:.1f} to {hi:.1f} K"
    ),
    "drift_line": (
        "largest change in total energy per atom of each crystal over {length:g} fs: median "
        "{med:.3g}, largest {hi:.3g} meV/atom"
    ),
    "ladder_line": (
        "energy per atom above the start [meV/atom] at {mid:g} fs and at {end:g} fs: {copies}"
    ),
    "ladder_copy": "{t:.0f} K {mid:.1f}, {end:.1f}",
    "ladder_copy_blown": "{t:.0f} K blew up at {when:g} fs",
    "speed_line": "speed_table [s], first call and repeat: {cases}",
    "speed_line_case": "{case} {first:.3g}, {repeat:.3g}",
    # --- the plotters (raised as ValueError) ----------------------------------------
    "grid_mismatch": "visualize_crystal_forces: start_max_force has {n} values but crystal_batch holds {m} crystals",
    "drift_shape": (
        "visualize_energy_drift: crystal_energy should have shape (n_saved, n_structures) = "
        "({n_saved}, {n_structures}); found {found}"
    ),
    "scan_shape": (
        "visualize_timestep_scan: total_energy should have shape (n_saved, n_replicas) = "
        "({n_saved}, {n_replicas}); found {found}"
    ),
    "speed_view_columns": (
        "visualize_speed_table: speed_table should have the columns cueq, compile, first_call_s and "
        "repeat_s; missing {missing}"
    ),
    "ladder_shape": (
        "visualize_temperature_ladder: replica_energy should have shape (n_saved, n_temperatures) = "
        "({n_saved}, {n_temperatures}); found {found}"
    ),
    # --- every step: the names and their contract -------------------------------------
    "missing": "{step}: {name} is missing; the step file should create it",
    "not_batch": "{step}: {name} should be a Batch; found {found}",
    "not_model": "{step}: {name} should be a Toolkit model; found {found}",
    "unit": " in {unit}",
    "describe_shape": "{kind} of shape {shape}",
    "describe_length": "{kind} of length {n}",
    "not_numbers": "{step}: {name} should be numbers{unit}; found {found}",
    "not_one_number": "{step}: {name} should be one number{unit}; found {found}",
    "wrong_shape": "{step}: {name} should have shape {shape}{unit}; found shape {found}",
    "not_finite": (
        "{step}: {name} should be finite everywhere; found {bad} of {n} values that are not (nan or inf)"
    ),
    "not_positive": (
        "{step}: {name} should be above 0 everywhere; found {bad} of {n} values at or below 0 "
        "(smallest {smallest:.4g})"
    ),
    "not_integer": "{step}: {name} should hold whole numbers (step counts); found values with a fraction",
    "not_increasing": "{step}: {name} should increase from one saved row to the next; found rows that do not",
    "same_graphs": (
        "{step}: {name} should hold the same {n} graphs as crystal_batch (same atom counts, same order); "
        "found {m} graphs"
    ),
    # --- relax_build, relax_run ---------------------------------------------------------
    "same_precision": (
        "{step}: mace_model and crystal_batch should use the same number precision; "
        "found model {model} and positions {positions}"
    ),
    "force_vector": (
        "{step}: {name} should be the largest force on any atom, measured as the length of the "
        "force vector, in eV/Å; found values that differ for {k} of {n} crystals "
        "(for example {found:.4g} instead of {expected:.4g})"
    ),
    "crystal_count": "relax_build: crystal_batch should have {want} graphs (n_crystals); found {found}",
    "periodic_none": (
        "relax_build: every crystal should be periodic with a cell; found a batch with no pbc or no cell"
    ),
    "periodic_count": (
        "relax_build: every crystal should be periodic with a cell; found {nopbc} of {n} without full "
        "pbc and {nocell} with an empty cell"
    ),
    "threshold": (
        "relax_run: every relaxed_max_force should be at or below force_threshold ({threshold:g} eV/Å); "
        "found {over} of {n} above it (largest {largest:.4g} eV/Å)"
    ),
    "same_settings": (
        "{step}: the one-by-one timing should use the same model settings as the batched run "
        "(mace_model: {ref}); found a model with {found}"
    ),
    "single_sizes": (  # a note
        "unexpected: the crystals timed one by one hold {sizes} atoms, while the batch averages "
        "{mean:.0f} atoms per crystal; the projected one-by-one time depends on that choice"
    ),
    "relaxed_all_below": (  # printed under the force histograms
        "The largest force of every relaxed crystal is below the threshold (dashed line)."
    ),
    "relaxed_above": (  # printed under the force histograms
        "unexpected: {k} relaxed crystals are above the threshold"
    ),
    "settings_words": "cuEquivariance {cueq}, {compiled}, {dtype}",
    "on": "on",
    "off": "off",
    "compiled": "compiled",
    "not_compiled": "not compiled",
    # --- md_build, md_run ---------------------------------------------------------------
    "no_velocities": "md_build: md_batch should carry velocities; found none",
    "bad_velocities": "md_build: md_batch.velocities should be finite with shape ({atoms}, 3); found shape {found}",
    "md_finished": (
        "md_build: no graph of md_batch should be marked finished before the MD starts; found {k} of "
        "{n} marked finished (status 1 or more, left over from the relaxation)"
    ),
    "md_not_moved": "md_run: no atom moved in {k} of {n} crystals during the MD{hint}",
    "md_not_moved_hint": "; md_batch may still carry the relaxation's finished marks",
    "time_axis": (
        "md_run: time_fs should give the time of each saved energy row; {which} was recorded at "
        "{expected:g} fs but time_fs says {found:g} fs"
    ),
    "ladder_time_axis": (  # a note
        "unexpected: ladder_time_fs should give the time of each saved energy row; {which} was "
        "recorded at {expected:g} fs but ladder_time_fs says {found:g} fs"
    ),
    "time_axis_last": "the last row",
    "time_axis_row": "row {row}",
    # --- timestep_scan; some lines serve the ladder as well -----------------------------
    "scan_one_batch": (
        "{step}: the copies should run together in one batch, one graph for each entry of replica_dt "
        "({k}); found runs of {sizes} graphs"
    ),
    "copies_sizes": "{step}: every copy should be the same crystal; found copies with different atom counts",
    "copies_atoms": "{step}: every copy should be the same crystal; found copies with different atoms",
    "scan_positions": "{step}: every copy should start from the same positions; found copies that differ",
    "copies_periodic": (
        "{step}: the copies should be a periodic crystal (a cell and periodic boundaries on all three "
        "axes); found {found}; MACE-MPA-0 is a model for materials"
    ),
    "copies_periodic_none": "copies that carry no cell or no periodic boundaries",
    "copies_periodic_count": (
        "{nopbc} of {k} copies without periodic boundaries on all three axes and {nocell} with an empty cell"
    ),
    "scan_finished": (
        "{step}: no copy should be marked finished before the run starts; found {k} of {n} marked "
        "finished (status 1 or more, left over from the relaxation)"
    ),
    "scan_not_moved": (
        "{step}: the atoms of {still} of {k} copies did not move during the run, so their energy "
        "cannot drift{hint}"
    ),
    "copies_finished_hint": "; the copies may still carry the relaxation's finished marks",
    "scan_dt": (
        "{step}: replica_dt should be the timestep each copy ran with (fs); the run used {used} but "
        "replica_dt says {want}"
    ),
    "scan_distinct": (
        "{step}: replica_dt should hold two or more different timesteps, one for each copy, in fs; "
        "found {distinct} different timestep{s} among {n}"
    ),
    "scan_rows": "{step}: saved_step should hold two or more saved rows; found {n}",
    "scan_first_row": (
        "{step}: the first row of total_energy should be finite for every copy; found {k} of {n} "
        "copies that are not"
    ),
    "scan_none_stable": (
        "{step}: total_energy should stay finite and within {words} of the first row for at least "
        "one copy; found none"
    ),
    "scan_limit_atom": "{limit:g} eV per atom",
    "scan_limit_copy": "{limit:g} eV per copy",
    # --- temperature_ladder ---------------------------------------------------------------
    "ladder_one_batch": (
        "{step}: the copies should run together in one batch, one graph for each temperature "
        "(n_temperatures = {k}); found runs of {sizes} graphs"
    ),
    "ladder_cells": (
        "{step}: every copy should be the same crystal; found copies with different cells"
    ),
    "ladder_not_moved": (
        "{step}: the atoms of {still} of {k} copies did not move during the run{hint}"
    ),
    "ladder_flat": (
        "{step}: replica_energy of {still} of {k} copies does not change along the run, so their "
        "atoms did not move{hint}"
    ),
    "ladder_distinct": (
        "{step}: replica_temperature should hold a different temperature for each copy, in K; "
        "found {distinct} different temperature{s} among {n}"
    ),
    "ladder_first_row": (
        "{step}: the first row of replica_energy should be finite for every copy; found {k} of {n} "
        "copies that are not"
    ),
    "ladder_target": (
        "{step}: replica_temperature should be the temperature each copy's thermostat held (K); "
        "the run used {used} but replica_temperature says {want}"
    ),
    "ladder_whole_copy": (  # a note
        "replica_energy should be in eV per atom; its first row is about {value:.4g} eV, the size of "
        "the energy of a whole copy{atoms}; divide each copy's energy by its number of atoms"
    ),
    "ladder_whole_copy_atoms": " of {n} atoms",
    "ladder_order": (  # a note
        "unexpected: over the last third of the run, the copy at {hot:.0f} K sits below the copy at "
        "{cold:.0f} K ({hot_e:.0f} against {cold_e:.0f} meV per atom)"
    ),
    "ladder_below_start": (  # a note
        "unexpected: the energy of {k} of {n} copies falls below the first row, so the copies did "
        "not start from a relaxed crystal; the zero of the plot is the first row"
    ),
    "ladder_start_differs": (  # a note
        "unexpected: the first row of replica_energy differs between the copies by {spread:.3g} meV "
        "per atom; it should be the energy of the crystal before the first step, the same for every copy"
    ),
    "ladder_all_blown": (  # a note
        "unexpected: every copy blew up, so the order of the energies cannot be judged"
    ),
    "ladder_kinetic": (  # a note
        "unexpected: at the end of the run the copy at {hot:.0f} K had a lower kinetic temperature "
        "({hot_k:.0f} K) than the copy at {cold:.0f} K ({cold_k:.0f} K)"
    ),
    # --- speed_settings -------------------------------------------------------------------
    "speed_not_table": (
        "{step}: speed_table should be a table (pandas DataFrame); found {found}"
    ),
    "speed_columns": (
        "{step}: speed_table should have the columns cueq, compile, first_call_s and repeat_s; "
        "missing {missing}"
    ),
    "speed_flags": (
        "{step}: the {column} column of speed_table should hold True or False; found {found}"
    ),
    "speed_case_missing": "{step}: speed_table is missing the case {case}",
    "speed_case_twice": (
        "{step}: speed_table should hold each case once; found {case} {count} times"
    ),
    "speed_time": (
        "{step}: {column} should be a time in s, finite and above 0, for every case; found {found} "
        "for {case}"
    ),
    "speed_roles": (
        "{step}: setting_roles should be a dict with a short text for each of the keys cueq and "
        "compile; found {found}"
    ),
    "speed_roles_keys": "the keys {keys}",
    "speed_roles_none": "an empty dict",
    "speed_roles_empty": "no text for {keys}",
    "speed_case": "cuEquivariance {cueq}, compile {compile}",
    "speed_slower": (  # a note; the view prints it too
        "unexpected: with cuEquivariance and compile both on, a repeat took {both:.3g} s, longer "
        "than the {neither:.3g} s with both off"
    ),
    "speed_model": (  # a note
        "unexpected: no model with {case} was called while the file ran, so that row may come from "
        "other settings (models called: {found})"
    ),
    "rows_repeat": (
        "{step}: the {n} saved rows of {name} after the first hold exactly the same numbers, so they "
        "were not recorded along the run; keep a copy of the energies each time a row is saved"
    ),
    # --- running the files --------------------------------------------------------------
    "note": "{step}: {note}",  # how the check prints a note
    "earlier_missing": "{step}: the earlier step file {file} is missing in {work}",
    "earlier_failed": "{step}: could not run the earlier steps; {error}",
    "step_missing": "{step}: the step file {file} is missing in {work}",
    "stopped": "{label}: {file} stopped with {error}: {first_line}",
    # a name a script has and a notebook cell does not
    "script_name": "{step}: {file} uses {name}, which does not exist in a notebook cell; remove that line",
    "ran_in": "  ({file} ran in {seconds:.1f} s)",
    "ok": "{step}: OK ({n} names)",
    "check_took": "  (check took {seconds:.1f} s)",
    "usage": "usage: python -m helpers.agent03 check <{steps}>",
}


def _say(key: str, **values) -> str:
    """One learner-facing line from MESSAGES, filled in."""

    return MESSAGES[key].format(**values)



# ---------------------------------------------------------------------------
# Wording on the figures: plain axis labels "Quantity [unit]". Alt texts
# describe what the picture shows.
# ---------------------------------------------------------------------------
LABELS = {
    "grid": {
        "colorbar": "Largest force [eV/Å]",
        "alt": "Histogram of the largest force on an atom in each crystal at the start.",
    },
    "histograms": {
        "xlabel_relaxed": "Largest force after relaxation [eV/Å]",
        "xlabel_start": "Largest force at the start [eV/Å]",
        "xlabel": "Largest force [eV/Å]",
        "legend_start": "at the start",
        "legend_relaxed": "after relaxation",
        "ylabel": "Number of crystals",
        "threshold": "threshold",
        "alt": "Histograms of the largest force on an atom in each crystal on one axis: at the start in grey, after the relaxation in green. A dashed line marks the force threshold.",
    },
    "speedup": {
        "ylabel": "Time [s]",
        "batched": "batched",
        "one_by_one": "one by one",
        "projected": "projected from {n} structures",
        "alt": "Two bars: the time of the batched relaxation and the time of relaxing the same structures one by one, projected from the structures that were timed.",
    },
    "temperature": {
        "xlabel": "Crystal",
        "ylabel": "Starting temperature [K]",
        "alt": "The starting temperature of each crystal, one dot per crystal.",
    },
    "drift": {
        "xlabel": "Time [fs]",
        "ylabel": "Change in total energy [meV/atom]",
        "alt": "The change in total energy per atom since the start of the run, one thin line for each crystal.",
    },
    # The timestep scan has a plotter and a check and no cells in the notebook. Its alt text is a
    # placeholder, and the text says so.
    "timestep_scan": {
        "xlabel": "Time [fs]",
        "ylabel": "Change in total energy [meV]",
        "timestep": "{dt:g} fs",
        "alt": "PLACEHOLDER: change in total energy over time for copies of one crystal, one line for each timestep.",
    },
    "temperature_ladder": {
        "xlabel": "Time [fs]",
        "ylabel": "Potential energy above the relaxed crystal [meV/atom]",
        "temperature": "{t:.0f} K",
        "alt": (
            "Potential energy per atom above the relaxed crystal over time for copies of one "
            "crystal, one line for each temperature, coloured from cold (blue) to hot (red); "
            "a cross marks a copy that blew up."
        ),
    },
    "speed_table": {
        "cueq": "cuEquivariance",
        "compile": "Compile",
        "first_call_s": "First call [s]",  # the first_call_s column
        "repeat_s": "Repeat [s]",  # the repeat_s column
        "setting": "Setting",
        "role": "Role",
        "on": "on",
        "off": "off",
    },
}
