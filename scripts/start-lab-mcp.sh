#!/usr/bin/env bash
# JupyterLab with the MCP endpoint, from the one course environment.
# Usage, from anywhere: scripts/start-lab-mcp.sh [lab_port] [mcp_port]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
lab_port="${1:-8888}"
mcp_port="${2:-3001}"
cd "${root}"
set -a; . environment/runtime.env; set +a
export JUPYTER_CONFIG_PATH="${root}/environment/jupyter"
# Agent CLIs installed by setup: on PATH in JupyterLab terminals, config kept in the course runtime.
agents="${root}/.alchemi-runtime/agents"
if [[ -d "${agents}/bin" ]]; then
    export PATH="${agents}/bin:${PATH}"
    export CLAUDE_CONFIG_DIR="${agents}/claude-home"
    export CODEX_HOME="${agents}/codex-home"
    export DISABLE_AUTOUPDATER=1
    export DISABLE_UPDATES=1
fi
token_file="${root}/.alchemi-runtime/jupyter.token"
if [[ ! -s "${token_file}" ]]; then
    mkdir -p "$(dirname "${token_file}")"
    "${root}/.venv/bin/python" -c "import secrets; print(secrets.token_hex(24))" > "${token_file}"
fi
exec "${root}/.venv/bin/jupyter-lab" --no-browser --ip 127.0.0.1 --port "${lab_port}" \
    --ServerApp.port_retries=0 --IdentityProvider.token "$(cat "${token_file}")" \
    --ServerApp.root_dir "${root}" --MCPExtensionApp.mcp_port="${mcp_port}" \
    --LabApp.custom_css=True
