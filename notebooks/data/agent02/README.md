# Data of agentic notebook 02, "Many molecules, one batch"

Saved, verified defaults for the "Try it" pieces. Each loads in one call from `helpers/agent02.py`.

## `caffeine.xyz`: 24 atoms

## `phenacetin.xyz`: `helpers.load_phenacetin()`

- What: one molecule for "Try it: add a molecule of your own": phenacetin, C10H13NO2, 26 atoms. It is not one of the five lesson molecules (24, 21, 33, 20 and 49 atoms), so the count at its position is unique.
- Why this one: only H, C, N and O (inside AIMNet2's elements), neutral and closed-shell, small enough to run in a fraction of a second.
- Verified: the step ran with it, passed `check my_batch`, and the AIMNet2 call on the batch that holds it gave finite energies and forces that sum to zero per molecule. A fresh agent also read it as a learner's own structure file.
- Prints, when called: `load_phenacetin: phenacetin, 26 atoms, built with RDKit from its SMILES string`.

## `ethanol.xyz`, `pyridine.xyz`, `urea.xyz`: no loader

- What: ethanol (9 atoms), pyridine (11), urea (8); only H, C, N and O, neutral. Kept as files; no step of the lesson loads them.

## `helpers.load_rattled_molecules(n_structures)`: no file

- What: `n_structures` ASE structures for "Try it: CPU first, or straight to the GPU": the five lesson molecules in turn, each copy rattled by 0.02 Å (fixed seed), so the copies differ.
- Called without a number it returns 1,000 structures, 29,400 atoms (the size of the exercise; 0.46 s to build on a CPU).
- Prints, when called with 1,000: `load_rattled_molecules: 1,000 structures, the five lesson molecules in turn, 20 to 49 atoms each, 29,400 atoms in all, built with RDKit; every copy rattled by 0.02 Å`.
- Verified: measured from 100 to 50,000 structures; the sample passes `check build_routes`.

## `helpers.load_molecule(name)`: no file

- What: one of the five lesson molecules, built from its SMILES string with RDKit at each call: caffeine 24 atoms, aspirin 21, ibuprofen 33, paracetamol 20, capsaicin 49; 147 in all.
- Prints, when called: `load_molecule: <name>, <atoms> atoms, built with RDKit from its SMILES string`.

## Validated results

`validated-results.md` holds the numbers of the default run of the whole lesson, one section per step.

## Source, licence, how built

- Source: none outside the repository. Each structure is built from a public SMILES string with RDKit (BSD licence): ETKDG embedding with seed 7, then an MMFF94 force-field optimisation. The comment line of each file records the SMILES and the recipe. No dataset and no download is involved.
- Licence: the files are generated and carry the repository's licence (Apache 2.0, `LICENSE`).
- How built: `python build_defaults.py` (needs RDKit and ASE) rewrites the four files.
- Geometry: a force-field geometry, a plausible gas-phase conformer, not a reference structure; good for building a batch and one model call.
