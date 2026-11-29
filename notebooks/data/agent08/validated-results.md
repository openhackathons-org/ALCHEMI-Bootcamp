# Validated results: Paths of least resistance, batched
Run on NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 29 Nov 2026, nvalchemi-toolkit 77d3c9e, default data.
The run held the exclusive lock; at its start the GPU showed 2233 MiB in use, 0 % busy. The lesson states no timing.

## 🧪 Try it: build the paths
Default data: reactions: 3 reactions of 4 to 30 atoms (ammonia inversion, corannulene bowl inversion, malonaldehyde proton transfer), a relaxed reactant and product for each; built for this course with ASE, no outside data

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| paths | 3 | | `paths.group_layout` |
| images per path | 8, 8, 8 | | `paths.group_layout.num_graphs_per_group` |
| atoms per image: ammonia inversion | 4 | | `paths.num_nodes_per_graph` |
| atoms per image: corannulene bowl inversion | 30 | | `paths.num_nodes_per_graph` |
| atoms per image: malonaldehyde proton transfer | 9 | | `paths.num_nodes_per_graph` |

A correct run shows: one `Batch` of 24 images, three groups of 8 images, both ends included.
Expect differences: none; these counts follow from the data and `neb_settings`.

## 🧪 Try it: relax the paths and read the barriers
Default data: as above, the three paths of the step before.

`barriers` holds eV. The table under the energy profiles (`helpers.visualize_energy_profiles`) shows the same barriers in kcal/mol (1 eV = 23.0605 kcal/mol). The stopping step is the first logged step at which the path was finished, as the table and the line under `helpers.visualize_neb_log` show. The line under `helpers.visualize_energy_profiles` gives each barrier in eV and in kcal/mol.

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| ammonia inversion: stopped at step | 75 | step | `neb_log`, line under `visualize_neb_log` |
| ammonia inversion: barrier | 0.2413 | eV | `barriers` |
| ammonia inversion: barrier | 5.57 | kcal/mol | line under `visualize_energy_profiles` |
| ammonia inversion: converged | yes | | `converged` |
| corannulene bowl inversion: stopped at step | 142 | step | `neb_log`, line under `visualize_neb_log` |
| corannulene bowl inversion: barrier | 0.3867 | eV | `barriers` |
| corannulene bowl inversion: barrier | 8.92 | kcal/mol | line under `visualize_energy_profiles` |
| corannulene bowl inversion: converged | yes | | `converged` |
| malonaldehyde proton transfer: stopped at step | 95 | step | `neb_log`, line under `visualize_neb_log` |
| malonaldehyde proton transfer: barrier | 0.1987 | eV | `barriers` |
| malonaldehyde proton transfer: barrier | 4.58 | kcal/mol | line under `visualize_energy_profiles` |
| malonaldehyde proton transfer: converged | yes | | `converged` |

A correct run shows: all three paths relaxed in one `NEB` call, each stopped at its own step with its force at or below 0.003 eV/Å, and all three converged. Corannulene bowl inversion has the highest barrier and stops last.
Expect differences: in the validated runs of this build on this one GPU, corannulene bowl inversion stopped between steps 141 and 146, malonaldehyde proton transfer at 95 and ammonia inversion at 75; the barriers agreed to 0.01 kcal/mol for ammonia and malonaldehyde and to 0.09 kcal/mol for corannulene, and all three paths converged every time. Other GPUs were not tested. A path that does not converge, or a barrier that differs by more, is a reason to look closer.

## 🧪 Try it: saddle point or not
Default data: as above, the three relaxed paths of the step before.

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| ammonia inversion: image marked yes | 3 | | `saddle_table` |
| ammonia inversion: largest force there | 0.0000 | eV/Å | `saddle_table` |
| ammonia inversion: imaginary modes there | 1 | | `saddle_table` |
| corannulene bowl inversion: image marked yes | 3 | | `saddle_table` |
| corannulene bowl inversion: largest force there | 0.0016 | eV/Å | `saddle_table` |
| corannulene bowl inversion: imaginary modes there | 1 | | `saddle_table` |
| malonaldehyde proton transfer: image marked yes | 3 | | `saddle_table` |
| malonaldehyde proton transfer: largest force there | 0.0001 | eV/Å | `saddle_table` |
| malonaldehyde proton transfer: imaginary modes there | 1 | | `saddle_table` |

A correct run shows: one yes per path, at the highest image of each path: image 3 for ammonia inversion and malonaldehyde proton transfer, and image 3 or 4 for corannulene bowl inversion, whose two ends are mirror images. Images beside the top can also show one imaginary mode, but their largest force is above 0.005 eV/Å, so they are no. The two ends have no imaginary mode.
Expect differences: in the runs of this build on this one GPU, the largest force at the top of corannulene bowl inversion ranged from 0.0011 to 0.0018 eV/Å, and the highest image was the only yes on every path (image 3, or image 4 for corannulene in some runs), with one imaginary mode, every time. Other GPUs were not tested. Another image marked yes, or another count of imaginary modes, is a reason to look closer.

## 🧪 Try it: a vacancy hop in copper
Default data: copper vacancy hop: fcc copper, 107 atoms, one vacancy; the two ends of one hop, built for this course with ASE

The model is MACE-MPA-0 through Toolkit's built-in wrapper, float32, with cuEquivariance. `hop_barrier` holds eV; the line under `helpers.visualize_vacancy_hop` prints it with two decimals. The stopping step is the first logged step at which the path was finished, in the diagnostics log of the NEB run.

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| images in the path | 8 | | `hop_path.group_layout` |
| atoms per image | 107 | | `hop_path.num_nodes_per_graph` |
| barrier | 0.7070 | eV | `hop_barrier` |
| barrier, as printed | 0.71 | eV | line under `visualize_vacancy_hop` |
| highest image | 4 | | energy profile of `visualize_vacancy_hop` |
| stopped at step | 87 | step | diagnostics log of the NEB run |
| converged | yes | | last force in the log at or below `neb_settings["fmax"]` |

A correct run shows: one NEB call on one periodic path of 8 images, the cell the same on every image, a single smooth hump with its top between the ends, and a barrier of about 0.7 eV.
Expect differences: in ten runs of this build on this one GPU the barrier ranged from 0.7067 to 0.7070 eV, and the nine runs that kept the diagnostics log stopped at step 87 and converged. The hop is symmetric and the path has 8 images, so its top is image 3 in some runs and image 4 in others, with the same barrier. Other GPUs were not tested. A path that does not converge, or a barrier that differs by more than 0.01 eV, is a reason to look closer.
