# Validated results: Made to order
Run on NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (98 GB), 28 Nov 2026, nvalchemi-toolkit 77d3c9e930a3eab5f44b61a7ffaf161609e13be2, default data. The GPU was shared with other jobs during the run; this lesson states no timings.

## 🧪 Try it: AIMNet2 as it comes
Default data: load_nci_scans: three molecular pairs at ten separations, each point as the pair AB and the molecules A and B; 90 structures of 4 to 25 atoms; NCI Atlas (J. Řezáč and contributors, CC BY 4.0)
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| mean absolute error, 30 scan points, `base_energy` | 13.45 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, ammonia–benzoate, `base_energy` | 18.25 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, phenol–N-methylacetamide, `base_energy` | 16.20 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, propyne–methyl azide, `base_energy` | 5.88 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
A correct run shows: the bare MLIP misses the reference by several kcal/mol on every pair, most on the two polar pairs, ammonia–benzoate and phenol–N-methylacetamide.
Expect differences: in the second decimal; five runs on this GPU gave 13.45, 13.44, 13.44, 13.44 and 13.45 kcal/mol over the 30 points.

## 🧪 Try it: add D3
Default data: load_nci_scans: three molecular pairs at ten separations, each point as the pair AB and the molecules A and B; 90 structures of 4 to 25 atoms; NCI Atlas (J. Řezáč and contributors, CC BY 4.0)
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| mean absolute error, 30 scan points, `d3_energy` | 14.10 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, ammonia–benzoate, `d3_energy` | 19.39 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, phenol–N-methylacetamide, `d3_energy` | 19.06 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, propyne–methyl azide, `d3_energy` | 3.84 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
A correct run shows: `d3_energy` has one row per structure, in eV. D3 alone does not bring the curves to the reference: the mean absolute error over the 30 scan points stays close to the bare MLIP's (14.10 against 13.45 kcal/mol), because these pairs are bound mostly by electrostatics.
Expect differences: the same as for `base_energy` in the section above.

## 🧪 Try it: add electrostatics
Default data: load_nci_scans: three molecular pairs at ten separations, each point as the pair AB and the molecules A and B; 90 structures of 4 to 25 atoms; NCI Atlas (J. Řezáč and contributors, CC BY 4.0)
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| mean absolute error, 30 scan points, `composed_energy` | 0.34 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, ammonia–benzoate, `composed_energy` | 0.41 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, phenol–N-methylacetamide, `composed_energy` | 0.30 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, propyne–methyl azide, `composed_energy` | 0.32 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, 30 scan points, `base_energy` | 13.45 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, 205 NCIA pairs, `ncia_energy` | 1.52 | kcal/mol | `ncia_energy`, `helpers.load_ncia_references()`; the line under `helpers.visualize_ncia_accuracy` |
| mean absolute error, 205 NCIA pairs, bare MLIP (computed by the helper) | 8.00 | kcal/mol | the line under `helpers.visualize_ncia_accuracy` |
| largest force on an atom of ethanol, bare MLIP | 4.44 | eV/Å | the line under `helpers.visualize_single_molecule_check` |
| largest force on an atom of ethanol, with D3 | 4.45 | eV/Å | the line under `helpers.visualize_single_molecule_check` |
| largest force on an atom of ethanol, with electrostatics | 0.79 | eV/Å | the line under `helpers.visualize_single_molecule_check` |
| largest force on an atom of ethanol, with both | 0.78 | eV/Å | the line under `helpers.visualize_single_molecule_check` |
| O-H length of ethanol after relaxing, bare MLIP | 1.045 | Å | the line under `helpers.visualize_single_molecule_check` |
| O-H length of ethanol after relaxing, with both | 0.958 | Å | the line under `helpers.visualize_single_molecule_check` |
A correct run shows: the composed model follows the CCSD(T)/CBS reference on the three scans, where the bare MLIP and the bare MLIP with D3 do not; on the 205 NCIA pairs its mean absolute error is 1.52 kcal/mol, against 8.00 kcal/mol for the bare MLIP. On ethanol the largest force is far smaller with both terms than with the bare MLIP, and the O-H bond relaxed with the bare MLIP is longer. This shows what composition achieves on these examples; it is not a validation of the model.
Expect differences: in the second decimal for the errors; repeated runs on this GPU gave 0.34 kcal/mol on the scans and 1.52 kcal/mol on the NCIA pairs each time, and the same ethanol table.

## 🧪 Try it: compose a model without D3
Default data: load_nci_scans: three molecular pairs at ten separations, each point as the pair AB and the molecules A and B; 90 structures of 4 to 25 atoms; NCI Atlas (J. Řezáč and contributors, CC BY 4.0)
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| mean absolute error, 30 scan points, `base_energy` | 13.45 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, ammonia–benzoate, `base_energy` | 18.25 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, phenol–N-methylacetamide, `base_energy` | 16.20 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, propyne–methyl azide, `base_energy` | 5.88 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, 30 scan points, `composed_energy` | 0.34 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, ammonia–benzoate, `composed_energy` | 0.41 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, phenol–N-methylacetamide, `composed_energy` | 0.30 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, propyne–methyl azide, `composed_energy` | 0.32 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, 30 scan points, `no_d3_energy` | 2.03 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, ammonia–benzoate, `no_d3_energy` | 0.83 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, phenol–N-methylacetamide, `no_d3_energy` | 2.82 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, propyne–methyl azide, `no_d3_energy` | 2.45 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, 30 scan points, bare MLIP with D3 | 14.10 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, ammonia–benzoate, bare MLIP with D3 | 19.39 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, phenol–N-methylacetamide, bare MLIP with D3 | 19.07 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
| mean absolute error, propyne–methyl azide, bare MLIP with D3 | 3.84 | kcal/mol | the line under `helpers.visualize_interaction_curves` |
A correct run shows: without D3 the error is several times that of the composed model and well below that of the bare MLIP; the bare MLIP with D3 alone is worse than the bare MLIP on the two polar pairs and better on propyne–methyl azide.
Expect differences: in the second decimal; five runs on this GPU gave 2.03, 2.03, 2.04, 2.03 and 2.03 kcal/mol without D3.

## 🧪 Try it: find the lowest conformer
Default data: load_dipeptide_grid: 139 starting conformers of alanine dipeptide, 22 atoms each, on a 12 by 12 grid of the backbone angles phi and psi (5 starts with clashing atoms dropped); built with RDKit and ASE
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| energy of the highest relaxed conformer above the lowest | 9.74 | kcal/mol | `conformer_energy`; the line under `helpers.visualize_conformers` |
A correct run shows: the relaxed energies span several kcal/mol, and the viewer shows the lowest conformer.
Expect differences: runs on this GPU gave 9.65 to 10.00 kcal/mol. Several conformers end in one basin within 0.2 kcal/mol of each other, so which one is lowest also changed between runs.
