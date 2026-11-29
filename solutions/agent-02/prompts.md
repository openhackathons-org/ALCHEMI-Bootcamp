# Notebook 02, "Many molecules, one batch": default prompts and sample files

Not part of the notebook; never mentioned in it. One default prompt per step: the typical learner prompt, written
from the step's text, table and Hints alone, in a learner's words. The prompts were saved before they were tried
and were not tuned afterwards.

What the learner gives the agent first (shown by `helpers.show_session()`): the agent guide
`notebooks/AGENT-GUIDE.md`, then these three lines, plus one line naming the skill:

```text
notebook    notebooks/alchemi-agent-02-many-molecules-one-batch.ipynb
helpers     from helpers import agent02 as helpers
work in     notebooks/agent02_work/
use the nvalchemi-toolkit skill
```

After each step the learner asks the agent to analyze the results; the agent uses the `analyze-results` skill and the
helpers in `notebooks/helpers/visualize/agent02.py`.

| Step | Cell | Default prompt | Sample file | Check |
| --- | --- | --- | --- | --- |
| 1 `atomic_data` | `a02-07`, Example | load caffeine with data/agent02/caffeine.xyz and make it an AtomicData called caffeine_data. file agent02_work/atomic_data.py | `atomic_data.py` | `python -m helpers.agent02 check atomic_data` |
| 2 `batch` | `a02-11`, Example | make one batch from caffeine, aspirin, ibuprofen, paracetamol and capsaicin, helpers.load_molecule(name) for each. give me molecule_data and batch, file agent02_work/batch.py | `batch.py` | `... check batch` |
| 3 `my_batch` | `a02-15`, Try it, with the Hint | i have no molecule at hand. add the default, helpers.load_phenacetin(), to the batch as the third one, starting from molecule_data. give me my_batch, file agent02_work/my_batch.py | `my_batch_default.py` (the default), `my_batch.py` (a SMILES of the learner) | `... check my_batch` |
| 4 `build_routes` | `a02-18`, Try it | build one batch of that size three ways and time each: from the ASE objects on the CPU and then moved to the GPU, from the objects directly on the GPU, and directly from tensors. time the build only, once the coordinates exist. the structures: helpers.load_rattled_molecules(n_structures). give me build_table, file agent02_work/build_routes.py | `build_routes.py` | `... check build_routes` |
| 5 `model_call` | `a02-21`, Example | run aimnet2 on batch in one call, with the built-in toolkit wrapper. give me aimnet_model, energy and forces, file agent02_work/model_call.py | `model_call.py` | `... check model_call` |
| 6 `zarr_roundtrip` | `a02-26`, Example | save batch with its energy and forces to a zarr store and read it back. give me store_path and loaded_batch, file agent02_work/zarr_roundtrip.py | `zarr_roundtrip.py` (a new store), `zarr_append.py` (appends, the Fine control example) | `... check zarr_roundtrip` |

The sample of step 4 builds 1,000 structures with one warm-up build and the best of five timed builds; the tensor
route passes positions and atomic numbers only.

On a machine without a GPU the sample of step 4 builds all three routes on the CPU; the table then marks the order
"unexpected" and the step passes.

Tried with one fresh mid-tier agent, all six prompts in order, on CPU: every step check passed with no hand fix.
