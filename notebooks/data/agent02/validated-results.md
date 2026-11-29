# Validated results: Many molecules, one batch
Run on RTX PRO 6000 Blackwell Max-Q Workstation Edition, 28 Nov 2026, nvalchemi-toolkit 77d3c9e, default data.

## 🧪 Try it: from an xyz file to AtomicData
Default data: `data/agent02/caffeine.xyz`: caffeine, 24 atoms
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| `atom_categories` | shape (24,), atoms | 1 | `caffeine_data.atom_categories`; `helpers.visualize_fields(caffeine_data)` |
| `atomic_masses` | shape (24,), atoms | amu | `caffeine_data.atomic_masses`; `helpers.visualize_fields(caffeine_data)` |
| `atomic_numbers` | shape (24,), atoms | 1 | `caffeine_data.atomic_numbers`; `helpers.visualize_fields(caffeine_data)` |
| `energy` | shape (1, 1), structure, not set yet | eV | `caffeine_data.energy`; `helpers.visualize_fields(caffeine_data)` |
| `forces` | shape (24, 3), atoms, not set yet | eV/Å | `caffeine_data.forces`; `helpers.visualize_fields(caffeine_data)` |
| `positions` | shape (24, 3), atoms | Å | `caffeine_data.positions`; `helpers.visualize_fields(caffeine_data)` |
| `velocities` | shape (24, 3), atoms | √(eV/amu) | `caffeine_data.velocities`; `helpers.visualize_fields(caffeine_data)` |
| device | cuda:0 | - | `caffeine_data.positions.device` |
A correct run shows: the fields that are set (`atom_categories`, `atomic_masses`, `atomic_numbers`, `positions`, `velocities`) hold one row per atom, 24 rows. `energy`, one value for the whole molecule, and `forces` are listed as not set yet; the model call fills them in.
Expect differences: the device is `cpu` on a machine without a GPU.

## 🧪 Try it: five molecules in one Batch
Default data: load_molecule: <name>, built with RDKit from its SMILES string, for caffeine (24 atoms), aspirin (21), ibuprofen (33), paracetamol (20), capsaicin (49)
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| structures | 5 | - | `batch.num_graphs` |
| atom rows | 147 | - | `batch.num_nodes` |
| atoms per molecule, in batch order | caffeine 24, aspirin 21, ibuprofen 33, paracetamol 20, capsaicin 49 | - | `batch.num_nodes_per_graph`; `helpers.visualize_batch_rows(batch)` |
| device | cuda:0 | - | `batch.device` |
A correct run shows: 147 atom rows, the sum of the five atom counts, so no row is padding.
Expect differences: the order of the molecules follows the agent's list. The counts per molecule and the total of 147 should not differ.

## 🧪 Try it: add a molecule of your own
Default data: load_phenacetin: phenacetin, 26 atoms, built with RDKit from its SMILES string
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| position of phenacetin | 2 (the third molecule) | - | sample choice |
| atom counts, in batch order | [24, 21, 26, 33, 20, 49] | - | `my_batch.num_nodes_per_graph`; `helpers.visualize_batch_rows(my_batch)` |
| structures | 6 | - | `my_batch.num_graphs` |
A correct run shows: 26 at the chosen position; removing it leaves the five counts of `molecule_data` in their order. The step check tests exactly this: six structures, and the five lesson molecules keep their atom-count order.
Expect differences: the position is the learner's choice. The count 26 and the order of the other five should not differ.

## 🧪 Try it: CPU first, or straight to the GPU
Default data: load_rattled_molecules: 1,000 structures, the five lesson molecules in turn, 20 to 49 atoms each, 29,400 atoms in all, built with RDKit; every copy rattled by 0.02 Å
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| structures | 1,000 | - | `build_table` |
| atoms | 29,400 | - | `build_table` |
| time, from tensors | 7.8 | ms | `build_table`, best of 5 after one warm-up |
| time, from objects on the CPU, then moved | 49.9 | ms | `build_table`, best of 5 after one warm-up |
| time, from objects directly on the GPU | 80.4 | ms | `build_table`, best of 5 after one warm-up |
| order, fastest first | from tensors < from objects on the CPU, then moved < from objects directly on the GPU | - | `helpers.visualize_build_routes(build_table)` |
| slowest / fastest | 10 | - | from `build_table` |
| CPU then moved / from tensors | 6.4 | - | from `build_table` |
| directly on the GPU / CPU then moved | 1.6 | - | from `build_table` |
A correct run shows: building from tensors is fastest, building from objects on the CPU and moving once is next, and building each structure directly on the GPU, with one small move per structure, is slowest.
Expect differences: the times vary with the machine, its load and the agent's timing. In each of our runs the order held; the two routes from objects differed by 1.4 to 1.6 times on an idle GPU and by far more on a busy one. A different order is a reason to look closer at how the build was timed.

## 🧪 Try it: one model call on the batch
Default data: `batch` from "🧪 Try it: five molecules in one Batch"; AIMNet2 through `AIMNet2Wrapper`, no Coulomb or D3 terms
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| caffeine: energy | -18517.488 | eV | `energy`; `helpers.visualize_energy_and_forces(...)` |
| caffeine: largest force | 3.822 | eV/Å | `forces`, largest per-atom vector norm; `helpers.visualize_energy_and_forces(...)` |
| aspirin: energy | -17653.474 | eV | `energy`; `helpers.visualize_energy_and_forces(...)` |
| aspirin: largest force | 5.418 | eV/Å | `forces`, largest per-atom vector norm; `helpers.visualize_energy_and_forces(...)` |
| ibuprofen: energy | -17872.166 | eV | `energy`; `helpers.visualize_energy_and_forces(...)` |
| ibuprofen: largest force | 6.178 | eV/Å | `forces`, largest per-atom vector norm; `helpers.visualize_energy_and_forces(...)` |
| paracetamol: energy | -14027.280 | eV | `energy`; `helpers.visualize_energy_and_forces(...)` |
| paracetamol: largest force | 4.279 | eV/Å | `forces`, largest per-atom vector norm; `helpers.visualize_energy_and_forces(...)` |
| capsaicin: energy | -26743.124 | eV | `energy`; `helpers.visualize_energy_and_forces(...)` |
| capsaicin: largest force | 4.821 | eV/Å | `forces`, largest per-atom vector norm; `helpers.visualize_energy_and_forces(...)` |
| `energy` shape | (5, 1) | - | `energy.shape` |
| `forces` shape | (147, 3) | - | `forces.shape` |
A correct run shows: one energy per structure and one force per atom from one call; the largest force is on ibuprofen.
Expect differences: on another GPU energies and forces can differ in the last digits; shapes should not differ. These are values of the bare AIMNet2 model, not accurate energies; a later lesson adds the missing terms.

## 🧪 Try it: save the results with Zarr
Default data: `batch` with `energy` and `forces` from "🧪 Try it: one model call on the batch"
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| structures, atoms in the store | 5, 147 | - | `helpers.visualize_store(...)` first line |
| `atom_categories` | shape (147,), int64, per atom | - | `helpers.visualize_store(...)` table |
| `atomic_masses` | shape (147,), float32, per atom | - | `helpers.visualize_store(...)` table |
| `atomic_numbers` | shape (147,), int32, per atom | - | `helpers.visualize_store(...)` table |
| `energy` | shape (5, 1), float64, per structure | - | `helpers.visualize_store(...)` table |
| `forces` | shape (147, 3), float32, per atom | - | `helpers.visualize_store(...)` table |
| `neighbor_matrix` | shape (147, 64), int32, per atom | - | `helpers.visualize_store(...)` table |
| `num_neighbors` | shape (147,), int32, per atom | - | `helpers.visualize_store(...)` table |
| `positions` | shape (147, 3), float32, per atom | - | `helpers.visualize_store(...)` table |
| `velocities` | shape (147, 3), float32, per atom | - | `helpers.visualize_store(...)` table |
| read back equals saved | yes | - | `helpers.visualize_store(...)` last line |
A correct run shows: the store holds the five structures and 147 atoms, and `atomic_numbers`, `positions`, `energy` and `forces` read back equal to what was saved.
Expect differences: none in the field list or the comparison for the default data.
