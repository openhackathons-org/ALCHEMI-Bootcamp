# Agent 08 data: the default reactions and the copper vacancy hop
The file holds five molecular reactions; the lesson loads three of them (ammonia inversion, corannulene bowl inversion, malonaldehyde proton transfer).

`reactions-v2.extxyz` holds the saved, verified default reactions of notebook 08,
"Paths of least resistance, batched". `helpers.load_reactions(model)` reads it.

## What

Ten frames, two per reaction (`end=reactant`, `end=product`), the reaction
name in `reaction=`. Atoms are matched by index between the two ends, and the
product is already laid over the reactant.

| Reaction | Atoms | Kind |
| --- | --- | --- |
| ammonia inversion | 4 | conformational |
| ethane rotation | 8 | conformational |
| corannulene bowl inversion | 30 | conformational |
| HCN to HNC | 3 | bond-changing |
| malonaldehyde proton transfer | 9 | bond-changing |

## Source and licence

Built in this repository with ASE (`ase.build.molecule` for NH3 and C2H6,
hand-written coordinates for HCN, malonaldehyde and corannulene): the builders in
`helpers/agent08.py`, `REACTIONS`. No outside data. Same licence as the
repository (Apache-2.0).

## How built

```python
import torch
from helpers import agent08
model = agent08.load_model(torch.device("cpu"))   # AIMNet2 (agent08.MODEL_NAME) + Coulomb (15 Å)
agent08.save_default_reactions(model)              # relaxes all ends to 0.0002 eV/Å and writes reactions-v2.extxyz
```

Built on 2026-11-26, CPU, nvalchemi-toolkit 0.3.0, with the notebook's model:
AIMNet2 with its Coulomb term.

## Verification

- Largest force on an atom, per end, with the notebook's model: 0.00000 to
  0.00014 eV/Å. The loader accepts an end at or below 0.0005 eV/Å and relaxes
  the ends again with the model at hand when one is above it.
- With `neb_settings = dict(num_images=8, fmax=0.003, regular_fmax=0.03,
  n_steps=600)` all four paths converge (stops at steps 74, 97, 248, 94 on
  CPU); barriers 5.57, 1.73, 51.88 and 4.58 kcal/mol; every top image (image
  3) has exactly one imaginary mode, -1003, -244, -2008 and -1264 cm^-1 from
  `model.compute_hessian`, and a force at or below 0.0016 eV/Å. The three
  step checks pass with the sample files (paths, neb, saddle).
- Model fit: the reactions are small neutral molecules of H, C, N, O, the
  domain of AIMNet2; the model is AIMNet2 with its Coulomb term.

## The copper vacancy hop (section 4)

`copper-vacancy-hop.extxyz` holds the two ends of one vacancy hop in fcc copper;
`helpers.load_copper_vacancy_hop()` reads it. Two frames (`end=reactant`,
`end=product`), each with the periodic cell and `pbc="T T T"`.

- 3x3x3 conventional cell of fcc copper with one vacancy: 107 atoms. In the
  product the nearest neighbour `hopping_atom=7` has moved into the vacancy,
  inside the cell. Same atoms in the same order, same cell.
- Lattice constant 3.640 Å, MACE-MPA-0's own: the minimum of an energy scan
  of the perfect 108-atom cell (31 points from 3.55 to 3.70 Å, parabola
  through the seven around the lowest), `helpers.agent08.copper_lattice_constant`.
- Both ends relaxed at fixed cell with MACE-MPA-0 (Toolkit's built-in wrapper,
  float32, cuEquivariance) to a largest force of 0.0001 eV/Å, then wrapped
  into the cell.
- Built with ASE (`ase.build.bulk`) in this repository; no outside data. Same
  licence as the repository (Apache-2.0).

```python
import torch
from nvalchemi.models.mace import MACEWrapper
from helpers import agent08
model = MACEWrapper.from_checkpoint("medium-mpa-0", device=torch.device("cuda"),
                                    dtype=torch.float32, enable_cueq=True)
agent08.save_copper_vacancy_hop(model)   # scans the lattice constant, relaxes both ends, writes the file
```

Built on 2026-11-29 on the course GPU (RTX PRO 6000 Blackwell), nvalchemi-toolkit 77d3c9e.

