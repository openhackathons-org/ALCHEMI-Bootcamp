import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import DynamicsStage
from nvalchemi.dynamics.mep import NEB, ClimbingImageConfig, interpolate_paths
from nvalchemi.hooks import DynamicsContext
from nvalchemi.models.mace import MACEWrapper

# --- the two ends of the hop: fcc copper, 107 atoms, periodic cell that stays fixed ---
reactant, product = helpers.load_copper_vacancy_hop()

# --- MACE-MPA-0 through Toolkit's built-in wrapper; float32, cuEquivariance kernels on a CUDA GPU ---
mace_model = MACEWrapper.from_checkpoint("medium-mpa-0", device=device, dtype=torch.float32,
                                         enable_cueq=device.type == "cuda")

# --- one path of neb_settings["num_images"] images, both ends included; cell and pbc go into every image ---
initial = Batch.from_data_list([AtomicData.from_atoms(reactant, device=device)], device=device)
final = Batch.from_data_list([AtomicData.from_atoms(product, device=device)], device=device)
path = interpolate_paths(initial, final, num_images=neb_settings["num_images"])
dtype = path.positions.dtype
n_atoms = path.num_nodes_per_graph.tolist()
# interpolate_paths drops energy, forces and velocities; the NEB optimizer reads all three
path.add_key("energy", [torch.zeros(1, device=device, dtype=dtype) for _ in n_atoms], level="system")
path.add_key("forces", [torch.zeros(n, 3, device=device, dtype=dtype) for n in n_atoms], level="node")
path.add_key("velocities", [torch.zeros(n, 3, device=device, dtype=dtype) for n in n_atoms], level="node")

# --- relax the path with a climbing image, the lesson's settings ---
neb = NEB(
    model=mace_model,
    spring=0.1,
    fmax=neb_settings["fmax"],          # eV/A, largest per-atom force norm, where the path stops
    n_steps=neb_settings["n_steps"],    # step budget of the run
    climbing=ClimbingImageConfig(
        mode="after_regular",
        regular_fmax=neb_settings["regular_fmax"],  # eV/A, where climbing starts
    ),
    diagnostics_log_path=work_dir / "hop_neb_log.csv",
)
hop_path = neb.run(path.clone())

# --- barrier in eV: highest image between the ends minus the first image, from a fresh model call ---
check = hop_path.clone()
context = DynamicsContext(batch=check, model=mace_model)
for hook in mace_model.make_neighbor_hooks():   # neighbor lists for the relaxed positions
    hook(context, DynamicsStage.BEFORE_COMPUTE)
hop_energy = mace_model(check)["energy"].detach().reshape(-1)   # eV, one value per image
hop_barrier = float(hop_energy[1:-1].max() - hop_energy[0])
