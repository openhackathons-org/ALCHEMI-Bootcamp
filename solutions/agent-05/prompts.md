# Default prompts of notebook 05, "Guest model"

One prompt per step: a typical learner prompt, each given to a fresh mid-tier agent (Sonnet) that had
only the prompt, the session lines and the official `nvalchemi-toolkit` skill. The line under each
prompt says what came back. Where the sample files beside this note come from is in `README.md`.

## Example: wrap AceFF 2.0 (`aceff_wrapper`)

The notebook prints this prompt:

```text
use the nvalchemi-toolkit skill
- wrap a model toolkit has no wrapper for, so i can use it wherever a built-in model is: relaxation, md, pipelines
- model: AceFF 2.0 from Acellera (Acellera/AceFF-2.0 on hugging face), loaded with the torchmd-net package
- it has open weights, covers small organic molecules and takes the total charge
- first tell me what has to be converted between the two libraries
- write agent05_work/aceff_wrapper.py with one wrapper class
- give me aceff_model: built from that class, on the gpu, energy in eV, forces in eV/Å
```

Tried twice: on a GPU (25 Nov 2026) and on a CPU with the step check (26 Nov 2026). Both passed.

## Try it: the guest beside the composed model (`aceff_pairs`)

Written from the step's sentences and table alone:

```text
use the nvalchemi-toolkit skill
- evaluate the molecule pairs with aceff_model; the structures are in scan_structures
- pack them into one batch first
- write agent05_work/aceff_pairs.py
- give me scan_batch, aceff_energy
```

The prompt of 26 Nov 2026 took a ready `scan_batch` and was tried twice on a GPU, once with the
step check; both passed. This prompt, for the loader that returns structures (28 Nov 2026), has
not been tried by a fresh agent yet.

## Try it: relax a batch with the guest model (`aceff_relax`)

Written from the step's sentences and table alone, with the default data:

```text
use the nvalchemi-toolkit skill
- relax a batch of molecules with aceff_model; take the molecules from helpers.load_small_molecules()
- write agent05_work/aceff_relax.py
- give me relaxed_batch, relaxed_max_force, force_threshold
```

The same prompt with `helpers.load_molecules()` was tried on a GPU with the step check
(26 Nov 2026) and passed; the sample is its file with two print lines changed and the loader
renamed (28 Nov 2026).
