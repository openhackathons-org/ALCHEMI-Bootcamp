# Validated results: Hooked in at every step
Run on NVIDIA RTX PRO 6000 Blackwell Max-Q, shared with other jobs during the run, 2026-11-28, nvalchemi-toolkit 77d3c9e, default data, `run_settings` with `seed=0`.

Evidence: the values below come from the final run of the notebook (seed 0). "The validated runs" are that run, five earlier runs of the notebook with seed 0, two runs of the same sample code with seed 0, and one run of the sample code with each of seeds 1, 2 and 3, all on the same GPU.

## 🧪 Try it: interaction energy during a run
Default data: prepare_complexes: three molecular complexes at their equilibrium geometries, 25, 14 and 27 atoms: phenol - N-methylacetamide, propyne - methyl azide, phenol - N-methylpropan-2-imine; NCI Atlas (J. Řezáč and contributors, CC BY 4.0); with the composed model of "Made to order"

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| records along the run | 100, steps 0 to 990 | MD step | `saved_step` |
| log records | 300: 3 complexes at 100 logged steps, steps 0 to 990; 100 saved frames of each complex | | `plain_log`, `plain_store`, printed line of `visualize_frames_and_log` |
| interaction energy at the starting structure, phenol - N-methylacetamide | -11.58 | kcal/mol | `start_interaction_energy`, printed line of `visualize_interaction_energy` |
| interaction energy at the starting structure, propyne - methyl azide | -3.06 to -3.04 | kcal/mol | `start_interaction_energy`, printed line of `visualize_interaction_energy` |
| interaction energy at the starting structure, phenol - N-methylpropan-2-imine | -12.20 | kcal/mol | `start_interaction_energy`, printed line of `visualize_interaction_energy` |
| mean along the run, phenol - N-methylacetamide | -5.41 | kcal/mol | `interaction_energy`, printed line of `visualize_interaction_energy` |
| mean along the run, propyne - methyl azide | -1.16 | kcal/mol | `interaction_energy`, printed line of `visualize_interaction_energy` |
| mean along the run, phenol - N-methylpropan-2-imine | -3.26 | kcal/mol | `interaction_energy`, printed line of `visualize_interaction_energy` |

A correct run shows: for every complex the mean along the run is weaker (closer to zero) than the value at the starting structure; the first record lies close to the starting value, since the run starts at rest.

Expect differences: a 1000 K run is chaotic, so the values along the run differ between runs, GPUs and seeds. In the validated runs the means ranged from -5.41 to -6.15, -1.16 to -1.18 and -3.26 to -3.47 kcal/mol, and the seed-0 runs differed from each other by up to 0.01 kcal/mol. The starting values agreed within 0.03 kcal/mol (propyne - methyl azide gave -3.04 in most runs, the run above among them, and -3.06 in two). In every validated run the interaction was weaker along the run than at the starting structure.

## 🧪 Try it: add separation and nearest contact
Default data: as above.

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| largest separation, phenol - N-methylacetamide | 5.24 | Å | `separation`, printed line of `visualize_separation` |
| largest separation, propyne - methyl azide | 5.41 | Å | `separation`, printed line of `visualize_separation` |
| largest separation, phenol - N-methylpropan-2-imine | 5.80 | Å | `separation`, printed line of `visualize_separation` |
| largest nearest contact, phenol - N-methylacetamide | 3.36 | Å | `nearest_contact`, printed line of `visualize_separation` |
| largest nearest contact, propyne - methyl azide | 3.76 | Å | `nearest_contact`, printed line of `visualize_separation` |
| largest nearest contact, phenol - N-methylpropan-2-imine | 3.09 | Å | `nearest_contact`, printed line of `visualize_separation` |

A correct run shows: both distances for each complex on the same saved steps as the interaction energy, each growing from its value at the starting structure (separation 4.69, 3.34 and 4.84 Å; nearest contact 1.77, 2.82 and 1.77 Å).

Expect differences: a 1000 K run is chaotic, so the largest separation and the largest nearest contact differ between runs, GPUs and seeds. In the validated runs the largest separations ranged from 5.24 to 5.32, 5.41 to 5.57 and 5.74 to 5.90 Å, and the largest nearest contacts from 2.97 to 3.36, 3.57 to 3.76 and 3.06 to 3.13 Å; the seed-0 runs agreed to 0.01 Å.

## 🧪 Try it: freeze atoms with a hook
Default data: as above.

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| frozen atoms (fragment A of each complex) | 33 of 66 | atoms | `frozen_mask`, printed line of `visualize_displacement` |
| largest displacement of a frozen atom from the first saved frame, frozen run | 0.000 | Å | printed line of `visualize_displacement` |
| largest displacement of a free atom from the first saved frame, frozen run | 5.665 | Å | printed line of `visualize_displacement` |

A correct run shows: the frozen atoms stay at 0 Å from the first saved frame for the whole run, while the free atoms of fragment B move by several Å.

Expect differences: the free atoms' largest displacement differs between runs, GPUs and seeds; in the validated runs it ranged from 4.92 to 5.66 Å. The frozen atoms stayed at 0.000 Å in every validated run.

## 🧪 Try it: retire a complex past a distance limit
Default data: as above.

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| distance limit on the nearest contact | 3.5 | Å | the limit of the validated run |
| retired complex | propyne - methyl azide | | `stop_step`, printed line of `visualize_retired` |
| step of retirement | 440 | MD step | `stop_step`, printed line of `visualize_retired` |
| phenol - N-methylacetamide | ran to the end (stop step -1, status 0) | | `stop_step`, `final_status` |
| phenol - N-methylpropan-2-imine | ran to the end (stop step -1, status 0) | | `stop_step`, `final_status` |

A correct run shows: one complex is retired once its nearest contact passes the limit and stands still in the saved frames from then on; the other two run to the end.

Expect differences: a 1000 K run is chaotic, so the nearest contacts, and with them which complex passes a given limit and when, differ between runs, GPUs and seeds. In the two validated seed-0 runs with the 3.5 Å limit, propyne - methyl azide was retired at step 440 both times. In the validated runs its largest nearest contact was between 3.57 and 3.76 Å, above the 3.5 Å limit, and the other two complexes stayed at or below 3.36 Å. A limit read from your own section 2 plot retires one complex when the run starts the same way as that plot.
