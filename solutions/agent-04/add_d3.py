from nvalchemi.models.dftd3 import DFTD3ModelWrapper
from nvalchemi.models.pipeline import PipelineGroup, PipelineModelWrapper

# D3(BJ) with the parameters of this AIMNet2 checkpoint, as an independent term: AIMNet2 and D3 each give
# their own energy and forces, and the pipeline sums them.
d3_term = DFTD3ModelWrapper(**helpers.d3_settings()).to(device)
d3_model = PipelineModelWrapper(groups=[
    PipelineGroup(steps=[aimnet_model]),
    PipelineGroup(steps=[d3_term]),
])

scan_batch = helpers.prepare_model_batch(scan_batch, d3_model)
d3_energy = d3_model(scan_batch)["energy"].detach()  # (90, 1), eV
print("d3_energy", tuple(d3_energy.shape))
