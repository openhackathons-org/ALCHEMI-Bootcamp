<!-- markdownlint-disable MD033 -->

<img src="shared/alchemi-banner-left.png" alt="NVIDIA ALCHEMI: AI for Chemistry and Materials Science" width="100%">

# NVIDIA ALCHEMI Toolkit tutorials

[**Launch the ALCHEMI tutorials on NVIDIA Brev**](https://bit.ly/learn-alchemi)

Build GPU-accelerated atomistic simulation workflows with NVIDIA ALCHEMI
Toolkit. The tutorials come in two tracks:

- **Agentic track (default):** you direct a coding agent, and the agent writes the
  Toolkit code. The quick tour and nine lessons.
- **Core track:** you read and run the Toolkit code yourself. Four modules.

**Both tracks start with [00, Toolkit quick tour](notebooks/alchemi-core-00-quick-tour.ipynb).**

## Agentic track

In each lesson you write the prompt, your agent writes the step's code into
the notebook, you read it and run it, and the agent analyzes the result
against a validated run. The lessons do not require you to write code: your
ideas and your domain expertise decide what gets done.


|     | Lesson                                                                                           | What you will do                                                                                               |
| --- | ------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------- |
| 00  | [Toolkit quick tour](notebooks/alchemi-core-00-quick-tour.ipynb) | Choose research systems and run a complete batched relaxation. |
| 01  | [Meet your agent](notebooks/alchemi-agent-01-meet-your-agent.ipynb)                              | Get your agent working with you on chemistry and materials problems, using Toolkit, in ten minutes.            |
| 02  | [Many molecules, one batch](notebooks/alchemi-agent-02-many-molecules-one-batch.ipynb)           | Learn how to batch structures in Toolkit, pack them into one batch, and save what you compute.                    |
| 03  | [Ready-made](notebooks/alchemi-agent-03-ready-made.ipynb)                                        | Relax a batch of crystals and run dynamics on them with models supported out of the box.                       |
| 04  | [Made to order](notebooks/alchemi-agent-04-made-to-order.ipynb)                                  | Compose one model from an MLIP, electrostatics and dispersion, and see what each term adds.                    |
| 05  | [Guest model](notebooks/alchemi-agent-05-guest-model.ipynb)                                      | Wrap your own model, or one you just read about, to run in Toolkit.                                            |
| 06  | [Hooked in at every step](notebooks/alchemi-agent-06-hooked-in-at-every-step.ipynb)              | Record your own quantities, hold atoms in place and stop a single system while a batch runs.                   |
| 07  | [One out, one in](notebooks/alchemi-agent-07-one-out-one-in.ipynb)                               | Run a multi-stage MD study on thousands of trajectories and keep the GPU full from the first step to the last. |
| 08  | [Paths of least resistance, batched](notebooks/alchemi-agent-08-paths-of-least-resistance.ipynb) | Find reaction paths for many systems in one batch and test their saddle points.                                |
| 09  | [Small-batch distilled](notebooks/alchemi-agent-09-small-batch-distilled.ipynb)                  | Build a dataset and distill a small, fast model for your task.                                                 |


### Bring an agent

The agentic track needs a coding agent that runs in a terminal. On the Brev
instance two are installed, and both are already connected to JupyterLab
through MCP and to the `nvalchemi-toolkit` skill:


| Agent                        | Start it with            | What you need                                                                                                                                     |
| ---------------------------- | ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Claude Code                  | `claude`                 | your own account                                                                                                                                  |
| Codex                        | `codex`                  | your own account                                                                                                                                  |
| Codex on a free NVIDIA model | `codex --profile nvidia` | a free API key from [build.nvidia.com](https://build.nvidia.com); see [Run your agent on a free NVIDIA model](deployment/nvidia-models/README.md) |


Open a terminal in JupyterLab (**File > New > Terminal**), start the agent,
and point it to [`notebooks/AGENT-GUIDE.md`](notebooks/AGENT-GUIDE.md).
After the quick tour,
[Meet your agent](notebooks/alchemi-agent-01-meet-your-agent.ipynb) takes
you through the first prompt.

An agent without MCP tools works too: it writes each step to a file, and you %load that file into the notebook cell. Lesson 01 shows both ways.

## Core track

The Core track teaches the core concepts and workflows of NVIDIA ALCHEMI
Toolkit the old-fashioned way - through code you read and run yourself.


|     | Module                                                                                        | What you will do                                                                                   | Time      |
| --- | --------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- | ---------: |
| 00  | [Toolkit quick tour](notebooks/alchemi-core-00-quick-tour.ipynb)                              | Choose research systems and run a complete batched relaxation.                                     | 5–10 min  |
| 01  | [Toolkit fundamentals and data structures](notebooks/alchemi-core-01-data-and-batching.ipynb) | Create `AtomicData`, pack several structures into a `Batch`, and work with Zarr data.              | 30 min    |
| 02  | [Simulate and compose](notebooks/alchemi-core-02-models-and-simulation.ipynb)                 | Compose a model and control molecular dynamics with a bias hook; optionally debug a failed update. | 40 min    |
| 03  | [Scale a study](notebooks/alchemi-core-03-scale-a-study.ipynb)                                | Build fixed-stage, `FusedStage`, and inflight routes for one molecular study.                      | 15–20 min |

For reference: [📦 Toolkit docs](https://nvidia.github.io/nvalchemi-toolkit/) and
[📄 Toolkit examples](https://nvidia.github.io/nvalchemi-toolkit/examples/).

## Prerequisites

### Background

- some familiarity with basic computational chemistry
- for the agentic track: a coding agent you can use (see
[Bring an agent](#bring-an-agent))

### Hardware

- a CUDA-capable NVIDIA GPU

## Running the tutorials

### Launch on NVIDIA Brev

[**Launch the ALCHEMI tutorials on NVIDIA Brev**](https://bit.ly/learn-alchemi)

### Run the tutorials locally

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/), clone
this repository, and run these commands from the repository root.

Create `.venv` from the exact packages recorded in `uv.lock`:

```bash
uv sync --locked --managed-python --python 3.12.13 \
  --no-default-groups --group kernel --group lab
```

This installs the tutorial runtime, Jupyter kernel support, and JupyterLab. It
leaves contributor test tools out of the learner environment. The managed
Python build includes the C headers used when Torch first compiles CUDA code.

Download and verify the model files used by the tutorials:

```bash
uv run --locked --no-sync --env-file environment/runtime.env \
  python environment/prewarm_assets.py
```

Start JupyterLab:

```bash
uv run --locked --no-sync --env-file environment/runtime.env jupyter lab
```

Open the URL printed by JupyterLab and begin with Module 00.

For the agentic track, add the MCP packages to the environment and start
JupyterLab with its MCP endpoint, so your agent can read and fill notebook
cells:

```bash
uv sync --locked --managed-python --python 3.12.13 \
  --no-default-groups --group kernel --group lab --group mcp
scripts/start-lab-mcp.sh
```

After Module 00, continue with Meet your agent.

For VS Code, open a notebook and select `.venv/bin/python` under **Select
Kernel > Python Environments**.

`pyproject.toml` declares the packages, and [`uv.lock`](uv.lock) records their
exact resolved versions. [`environment/runtime-pins.toml`](environment/runtime-pins.toml)
records the Toolkit commits and model checksums.

## Contributors

- [Ryan Reese](https://github.com/Ryan-Reese) created the ALCHEMI Toolkit
melting-point study.
- [Anoushka Bhutani](https://github.com/anoushka2000) developed companion
tutorial challenges.

## License

NVIDIA-authored source and course diagrams are licensed under
[Apache 2.0](LICENSE). The NVIDIA course banner and NVIDIA marks are excluded
from that grant.

Third-party packages, model checkpoints, CUDA components, data, and viewer code
use their own terms. NCI Atlas data are distributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) with attribution and
change notices. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[SOURCES_AND_LICENSES.md](SOURCES_AND_LICENSES.md).