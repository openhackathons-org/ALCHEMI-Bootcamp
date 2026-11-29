# Validated results: Ready-made
Run on NVIDIA RTX PRO 6000 Blackwell Max-Q (98 GB), 28 Nov 2026, nvalchemi-toolkit 77d3c9e, default data.

## 🧪 Try it: load crystals and a built-in model
Default data: load_crystals: 200 crystals of 8 to 128 atoms, 8,722 atoms in all: metals, semiconductors and salts built with ASE from published lattice constants, every atom rattled by 0.1 Å
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| crystals | 200 | | `crystal_batch.num_graphs` |
| atoms in all | 8,722 | | `crystal_batch.num_nodes_per_graph.sum()` |
| smallest `start_max_force` | 0.117 | eV/Å | the line under `helpers.visualize_crystal_forces` |
| median `start_max_force` | 3.37 | eV/Å | same |
| largest `start_max_force` | 20.85 | eV/Å | same |
A correct run shows: every crystal starts with a clear force from the rattle, from about a tenth of an eV/Å to tens of eV/Å.
Expect differences: none beyond the last digit; the crystals and the model are fixed.

## 🧪 Try it: relax the batch
Default data: the 200 crystals of `crystal_batch`
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| crystals at or below `force_threshold` | 200 of 200 | | the line under `helpers.visualize_relaxed_forces` |
| `force_threshold` | 0.05 | eV/Å | `force_threshold` |
| largest `relaxed_max_force` | 0.0499 | eV/Å | the line under `helpers.visualize_relaxed_forces` |
| `batch_seconds` | 0.75 to 0.77 | s | the line under `helpers.visualize_batch_speedup` |
| `single_seconds` (two crystals of 48 atoms; the batch averages 43.6) | 0.317 to 0.347, 0.060 to 0.068 | s | `single_seconds` |
| projected one-by-one time | 37.7 to 41.6 | s | the line under `helpers.visualize_batch_speedup` |
| speed-up of the batch | 50 to 54 | | same |
A correct run shows: every crystal ends at or below the threshold, and the batched run is far faster than the projected one-by-one time.
Expect differences: times vary with the GPU and the agent's settings, and the projected one-by-one time depends on which two crystals are timed: crystals of the same size can need very different numbers of steps (in the two runs, two 48-atom crystals took 0.317 to 0.347 s and 0.060 to 0.068 s). The batch stays faster by a wide margin, and all crystals end below the threshold.

## 🧪 Try it: prepare the MD run
Default data: the 200 relaxed crystals of `relaxed_batch`
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| mean `start_temperature` | 300.0 | K | the line under `helpers.visualize_start_temperature` |
| spread of `start_temperature` (standard deviation) | below 0.001 | K | same |
A correct run shows: every crystal starts at the temperature the agent chose; the sample chose 300 K.
Expect differences: the temperature is the agent's choice. The sample rescales each crystal to its target temperature, so its spread is nearly zero; an agent that does not rescale shows a real spread around the target.

## 🧪 Try it: a short MD with no thermostat
Default data: `md_batch`, the 200 relaxed crystals at 300 K
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| run length | 500 steps of 1 fs, 500 fs | fs | `time_fs[-1]` |
| median of the largest change in total energy per atom | 0.011 | meV/atom | the line under `helpers.visualize_energy_drift` |
| largest change in total energy per atom | 0.33 | meV/atom | same |
A correct run shows: flat lines; no crystal's total energy moves by more than a fraction of a meV per atom.
Expect differences: the values grow with the timestep and the run length; with a 1 fs step they stay well below 1 meV per atom.

## 🧪 Try it: a ladder of temperatures in one batch
Default data: load_copper_crystal: fcc copper, 64 atoms, built with ASE from its lattice constant; every atom on its lattice site, so it needs no relaxation
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| temperatures | 12, from 100 to 5,000, spaced by a constant ratio | K | `replica_temperature` |
| run length | 300 | fs | `ladder_time_fs[-1]` |
| energy above the start at the end, coldest copy (100 K) | 12.9 | meV/atom | the line under `helpers.visualize_temperature_ladder` |
| energy above the start at the end, hottest copy (5,000 K) | 595 | meV/atom | same |
| hotter copies above cooler ones at the end | yes, for all 12 | | same |
| rise between 150 fs and 300 fs, per copy from 100 K to 5,000 K | 0.7, 2.2, 4.4, 2.7, 2.0, 20.3, 5.2, 5.7, 18.5, 106.9, 93.4, 36.3 | meV/atom | the line under `helpers.visualize_temperature_ladder` |
| copies flagged by the plot helper | none | | `helpers.visualize_temperature_ladder` |
A correct run shows: one line per temperature. In the validated run (12 copies, random seed 0) each hotter copy ended above the cooler ones; between 150 and 300 fs the copies up to 1,720 K rose by about 20 meV/atom or less, those from 2,455 K up by 36 to 107 meV/atom.
Expect differences: the values, and whether every hotter copy ends above every cooler one, can differ with the agent's temperatures, their spacing, the friction, the timestep, the run length and the random seed.

## 🧪 Try it: turn the knobs for best performance
Default data: 50 of the 200 crystals of `crystal_batch`, 2,184 atoms, 10 L-BFGS steps per run
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| neither: first call, repeat | 1.64, 1.49 to 1.50 | s | the line under `helpers.visualize_speed_table` |
| cuEquivariance only: first call, repeat | 0.79 to 0.84, 0.20 to 0.23 | s | same |
| compile only: first call, repeat | 4.60 to 5.12, 1.35 to 1.36 | s | same |
| both: first call, repeat | 5.65 to 5.84, 0.16 to 0.17 | s | same |
| repeat(neither) / repeat(cuEquivariance) | 6.5 to 7.5 | | `speed_table.repeat_s` |
| repeat(compile) / repeat(neither) | 0.90 to 0.91 | | `speed_table.repeat_s` |
| first(compile) / first(neither) | 2.8 to 3.1 | | `speed_table.first_call_s` |
A correct run shows: cuEquivariance cuts the repeat time several-fold; compilation makes the first call slower and shortens the repeat only a little.
Expect differences: the times and ratios depend on the GPU and the agent's timing method. In the validated runs on this GPU, cuEquivariance cut the repeat 6.5 to 7.5 times in two runs (from about 1.5 s to between 0.20 and 0.23 s) and compilation alone cut it to 0.90 to 0.91 of the time with neither (1.35 to 1.36 s); if compilation gives the larger gain in your run, look closer at how the cases were timed.
