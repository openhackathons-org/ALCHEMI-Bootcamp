# Validated results: Meet your agent
Run on NVIDIA RTX PRO 6000 Blackwell Max-Q (98 GB), shared with other jobs during the run, 28 Nov 2026, nvalchemi-toolkit 77d3c9e, default data.
## 🧪 Try it: the energy of your molecule
Default data: caffeine: one molecule, 24 atoms (C8H10N4O2), built with RDKit from its SMILES string
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| number of atoms | 24 | atoms | `len(my_molecule)` |
| chemical formula | C8H10N4O2 | | `my_molecule.get_chemical_formula()` |
| `my_energy`, `AIMNet2Wrapper` as Toolkit ships it | -18517.4883 | eV | `my_energy`; the line `AIMNet2 energy: ... eV` the solution cell prints |
A correct run shows: caffeine, 24 atoms, and one finite energy in eV.
Expect differences: For the molecule from `helpers.load_caffeine()` at its saved geometry, `AIMNet2Wrapper` as Toolkit ships it gives this energy. Another model, or another geometry, gives another energy.
