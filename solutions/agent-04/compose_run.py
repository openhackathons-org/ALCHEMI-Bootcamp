from nvalchemi.models.pipeline import PipelineGroup, PipelineModelWrapper, PipelineStep

coulomb_model = helpers.DirectCoulombAdapter().to(device)

# Electrostatics joins AIMNet2 in one autograd group: AIMNet2 "charges" are written to batch.partial_charges,
# which the Coulomb term requires, and forces are -dE/dr of their summed energy, including the way the
# charges move with the atoms. The D3 group of d3_model stays as it is: its own energy and forces.
d3_group = d3_model.groups[-1]
composed_model = PipelineModelWrapper(groups=[
    PipelineGroup(
        steps=[PipelineStep(aimnet_model, wire={"charges": "partial_charges"}), coulomb_model],
        use_autograd=True,
    ),
    PipelineGroup(steps=d3_group.steps, use_autograd=d3_group.use_autograd),
])

scan_batch = helpers.prepare_model_batch(scan_batch, composed_model)
composed_energy = composed_model(scan_batch)["energy"].detach()  # (90, 1), eV

# Same model on the NCIA structures (AB, A, B per complex, loader order).
ncia_batch = Batch.from_data_list([AtomicData.from_atoms(a) for a in helpers.load_ncia()]).to(device)
ncia_batch = helpers.prepare_model_batch(ncia_batch, composed_model)
ncia_energy = composed_model(ncia_batch)["energy"].detach()  # (615, 1), eV
print("composed_energy", tuple(composed_energy.shape), "ncia_energy", tuple(ncia_energy.shape))
