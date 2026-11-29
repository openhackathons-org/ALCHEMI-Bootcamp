import torch
from ase.io import read
from nvalchemi.data import AtomicData

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # the GPU when there is one
atoms = read("data/agent02/caffeine.xyz")                                # an ASE Atoms object, 24 atoms
caffeine_data = AtomicData.from_atoms(atoms, device=device)
