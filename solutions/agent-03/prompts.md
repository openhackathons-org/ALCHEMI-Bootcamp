# Agent 03, "Ready-made": default prompts

The typical learner prompt of each step. Each is written from the step's
text, table and Hints alone. The result is drawn by the helper the step
names; the agent returns the named variables and draws nothing. The form of
each variable is in the helper's docstring (`help(helpers.<name>)`).

| Step | File | Helper that shows the result |
| --- | --- | --- |
| relax_build | `agent03_work/relax_build.py` | `helpers.visualize_crystal_forces(crystal_batch, start_max_force)` |
| relax_run | `agent03_work/relax_run.py` | `helpers.visualize_relaxed_forces(start_max_force, relaxed_max_force, force_threshold)`, `helpers.visualize_batch_speedup(batch_seconds, single_seconds, len(start_max_force))` |
| md_build | `agent03_work/md_build.py` | `helpers.visualize_start_temperature(start_temperature)` |
| md_run | `agent03_work/md_run.py` | `helpers.visualize_energy_drift(time_fs, crystal_energy, md_batch)` |
| temperature_ladder | `agent03_work/temperature_ladder.py` | `helpers.visualize_temperature_ladder(ladder_time_fs, replica_temperature, replica_energy)` |
| speed_settings | `agent03_work/speed_settings.py` | `helpers.visualize_speed_table(speed_table, setting_roles)` |

## The six prompts

Saved on 26 Nov 2026 from each step's text, table and Hints alone; updated
on 28 Nov 2026 for the new step texts (`crystals`, the cuEquivariance hint,
the one-by-one baseline, `load_copper_crystal`, `ladder_time_fs`). Nothing
a step does not say is in its prompt. The prompts were not run in this exact
wording; "How the prompts were tried" below says what was run.

relax_build:

> Write agent03_work/relax_build.py: pack the course crystals in crystals
> (a list of ASE Atoms) into one batch, load the built-in MACE-MPA-0
> wrapper with cuEquivariance (enable_cueq=True in
> MACEWrapper.from_checkpoint), and report the largest force on each
> crystal. Give me crystal_batch, mace_model and start_max_force.

relax_run:

> Write agent03_work/relax_run.py: relax every crystal in crystal_batch with
> mace_model, and time the batched run beside the relaxation of 20 single
> crystals, every tenth of the batch, one at a time. The one-by-one time is
> the mean of the 20 timings times the number of crystals. Give me
> relaxed_batch, relaxed_max_force, force_threshold, batch_seconds and
> single_seconds.

md_build:

> Write agent03_work/md_build.py: give the relaxed crystals in relaxed_batch
> starting velocities for an MD run with mace_model. Give me md_batch and
> start_temperature. Before the MD starts: what state is relaxed_batch in,
> and will the atoms move?

md_run:

> Write agent03_work/md_run.py: run md_batch with mace_model and no
> thermostat, and save the total energy of each crystal over time. Give me
> time_fs and crystal_energy.

temperature_ladder ("Try it"):

> Write agent03_work/temperature_ladder.py: with a thermostat, run copies of
> one crystal in a single batch, each held at a different temperature, from
> cold to far too hot, and record the potential energy per atom of each copy
> along the run. Use the crystal from helpers.load_copper_crystal(), with
> mace_model and n_temperatures copies. Every copy has the same positions and
> atomic_numbers; the temperature is one value per copy, shape
> (n_temperatures,), in K. Give me ladder_time_fs, replica_temperature and
> replica_energy.

speed_settings ("Try it"):

> Write agent03_work/speed_settings.py. MACE has two speed settings in
> Toolkit: cuEquivariance and model compilation. Time ten L-BFGS steps of
> MACE-MPA-0 on 50 crystals of crystal_batch, the same 50 in every case
> because without cuEquivariance the full batch needs much more memory,
> with cuEquivariance alone, compilation alone, both and neither,
> and explain what each setting is for. Give me speed_table and
> setting_roles.
> helpers.visualize_speed_table(...) shows them: speed_table is a pandas
> DataFrame, one row per case, with the columns cueq and compile (True or
> False), first_call_s and repeat_s (s); setting_roles is a dict with a text
> for cueq and one for compile.

## How the prompts were tried

- relax_build to md_run: an earlier wording, written by a fresh mid-tier
  agent from the step tables, ran on a GPU on 25 Nov 2026; all four files
  passed their step checks.
- temperature_ladder and speed_settings: an earlier wording of each was
  given to a fresh mid-tier agent on 26 Nov 2026.
