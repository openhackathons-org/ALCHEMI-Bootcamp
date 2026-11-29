# Validated results: Guest model
Run on NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 2026-11-28, nvalchemi-toolkit 77d3c9e, default data. The GPU was shared with other jobs during the run.

## 🧪 Try it: wrap AceFF 2.0
Default data: load_pair_scans: the three molecular pairs of "Made to order" at ten separations, each point as AB, A and B; 90 structures of 4 to 25 atoms; NCI Atlas (J. Řezáč and contributors, CC BY 4.0); with the composed model's energies on them

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| wrapper outputs | energy, forces | | the line printed by `helpers.visualize_wrapped_model_outputs(aceff_model)` |
| energy | (90, 1) | eV | same line |
| forces | (1140, 3) | eV/Å | same line |
| device | cuda:0 | | same line |

A correct run shows: one energy per structure and one force vector per atom, in eV and eV/Å, from a model on the GPU.
Expect differences: the device index can differ on a machine with several GPUs.

## 🧪 Try it: the guest beside the composed model
Default data: load_pair_scans: the three molecular pairs of "Made to order" at ten separations, each point as AB, A and B; 90 structures of 4 to 25 atoms; NCI Atlas (J. Řezáč and contributors, CC BY 4.0); with the composed model's energies on them

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| RMSE of the interaction energy between the two models, over the 30 scan points | 1.74 | kcal/mol | the line printed by `helpers.visualize_interaction_curves(scan_labels, composed=composed_energy, wrapped=aceff_energy)` |

In the plot the wrapped model, AceFF 2.0, is the green curve and the composed model, AIMNet2 + Coulomb + D3, the grey one.

A correct run shows: in each panel, a green curve beside the grey one.
Expect differences: the last digit can change with the GPU; a difference of several kcal/mol or more points to a lost charge, a changed order or energies not in eV.

## 🧪 Try it: relax a batch with the guest model
Default data: load_small_molecules: ethanol, acetate, aspirin, paracetamol and caffeine; 5 molecules of 7 to 24 atoms; built with RDKit from SMILES strings

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| `force_threshold` of this run | 0.05 | eV/Å | the line printed by `helpers.visualize_relaxed_forces(relaxed_batch, relaxed_max_force, force_threshold)` |
| largest force, ethanol | 0.0376 to 0.04997 | eV/Å | same line |
| largest force, acetate | 0.0451 to 0.0475 | eV/Å | same line |
| largest force, aspirin | 0.0477 to 0.0495 | eV/Å | same line |
| largest force, paracetamol | 0.0445 to 0.0448 | eV/Å | same line |
| largest force, caffeine | 0.0346 to 0.0451 | eV/Å | same line |
| molecules below the threshold | 5 of 5 | | same line |

A correct run shows: all five molecules end with their largest force below the threshold. A value just under the threshold, 0.0495 to 0.0500 eV/Å in the validated runs, is the convergence criterion at work: the relaxation stops a molecule as soon as its largest force drops below the threshold. Which molecule ends closest to the threshold differs from run to run.
Expect differences: each largest force depends on the agent's optimizer, step settings and threshold, and changes from run to run on a GPU.
