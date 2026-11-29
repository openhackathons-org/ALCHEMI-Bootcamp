# Run your agent on a free NVIDIA model

The Brev instance already has the Codex agent installed, connected to JupyterLab
through MCP and to the course skills, with a profile for NVIDIA hosted models.
Codex needs a model to drive it. With a free NVIDIA API key, that model can be one
NVIDIA hosts, such as Nemotron 3.5 Super.

## 1. Create an API key

Sign in at [build.nvidia.com](https://build.nvidia.com), open the profile menu,
choose **API Keys** and generate a key. It starts with `nvapi-`.

## 2. Start the agent

Open a terminal in JupyterLab (**File > New > Terminal**) and run:

```bash
cd ~/workspace/ALCHEMI-Bootcamp
read -rs -p "NVIDIA API key: " NVIDIA_API_KEY && export NVIDIA_API_KEY
codex --profile nvidia
```

Paste the key when asked; the terminal shows nothing while you paste. Codex starts
on the NVIDIA model. Continue with notebook 01, section 3, "Start a session".

## Choosing a model

The profile names one model. To use another, edit the `model` line in
`~/.codex/nvidia.config.toml`, or pass it once with `-m`:

```bash
codex --profile nvidia -m nvidia/nemotron-3.5-lightning-30b-a3b
```

| model | id |
| --- | --- |
| Nemotron 3.5 Super | `nvidia/nemotron-3.5-super-vl-120b-a12b` |
| Nemotron 3.5 Lightning | `nvidia/nemotron-3.5-lightning-30b-a3b` |
| Nemotron 3 Ultra | `nvidia/nemotron-3-ultra-550b-a55b` |

The full list is under **Models** at build.nvidia.com, with the **Free Endpoint**
filter.
