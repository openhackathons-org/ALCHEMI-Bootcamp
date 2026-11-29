#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Agentic layer for a Brev instance, run by scripts/brev-setup.sh after the kernel setup is ready.
# Adds JupyterLab with the Jupyter MCP endpoint to the course environment, installs Claude Code and
# Codex with the MCP server registered, installs the agent skills, and serves the course JupyterLab
# on the port of Brev's Jupyter link. Each step is recorded in ${ALCHEMI_RUNTIME_ROOT}/brev-agentic.txt.
# A failed step leaves the kernel-only setup in place.
#
# Environment: ALCHEMI_RUNTIME_ROOT and ALCHEMI_UV_BIN (exported by brev-setup.sh).
# Optional: ALCHEMI_BREV_SERVICE=none skips the systemd change (rehearsal on a shared machine),
#           ALCHEMI_LAB_PORT (8888), ALCHEMI_MCP_PORT (3001).

set -uo pipefail

course_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runtime_root="${ALCHEMI_RUNTIME_ROOT:?ALCHEMI_RUNTIME_ROOT must be set}"
uv_bin="${ALCHEMI_UV_BIN:?ALCHEMI_UV_BIN must be set}"
lab_port="${ALCHEMI_LAB_PORT:-8888}"
mcp_port="${ALCHEMI_MCP_PORT:-3001}"
service_mode="${ALCHEMI_BREV_SERVICE:-systemd}"
status_file="${runtime_root}/brev-agentic.txt"
bin_dir="${HOME}/.local/bin"
python_version="$(<"${course_root}/.python-version")"

: > "${status_file}"
record() { printf '%s=%s\n' "$1" "$2" | tee -a "${status_file}"; }
pin() { "${UV_PROJECT_ENVIRONMENT}/bin/python" -c 'import sys, tomllib; d = tomllib.load(open(sys.argv[1], "rb")); print(d["agents"][sys.argv[2]])' \
    "${course_root}/environment/runtime-pins.toml" "$1"; }

# shellcheck source=scripts/runtime-env.sh
source "${course_root}/scripts/runtime-env.sh"
alchemi_configure_runtime "${runtime_root}"
mkdir -p "${bin_dir}"
started="$(date +%s)"

# 1. JupyterLab and the MCP endpoint in the course environment (same lock, two more groups).
if "${uv_bin}" sync --project "${course_root}" --locked --managed-python --python "${python_version}" \
    --no-default-groups --group kernel --group lab --group mcp; then
    record lab_mcp_sync ok
else
    record lab_mcp_sync failed; exit 1
fi

# 2. Kernel and cell-number style where the course JupyterLab looks (scripts/run moves JUPYTER_DATA_DIR).
kernel_source="${HOME}/.local/share/jupyter/kernels/alchemi-core"
if [[ -f "${kernel_source}/kernel.json" ]]; then
    mkdir -p "${JUPYTER_DATA_DIR}/kernels" && cp -r "${kernel_source}" "${JUPYTER_DATA_DIR}/kernels/" \
        && record kernel_spec ok || record kernel_spec failed
else
    record kernel_spec missing
fi
mkdir -p "${JUPYTER_CONFIG_DIR}/custom" \
    && cp "${course_root}/environment/jupyter/custom/custom.css" "${JUPYTER_CONFIG_DIR}/custom/custom.css" \
    && record cell_numbers ok || record cell_numbers failed

# 3. Agent CLIs at pinned versions, checked against pinned sha256 values.
install_checked() {  # name url sha256 [tar member]
    local name="$1" url="$2" want="$3" member="${4:-}" work
    work="$(mktemp -d "${runtime_root}/agent-download.XXXXXX")"
    if ! curl -fsSL --retry 3 -o "${work}/download" "${url}"; then
        record "${name}" download_failed; return 1
    fi
    if [[ "$(sha256sum "${work}/download" | cut -d' ' -f1)" != "${want}" ]]; then
        record "${name}" checksum_mismatch; return 1
    fi
    if [[ -n "${member}" ]]; then
        tar -xzf "${work}/download" -C "${work}" "${member}" && mv "${work}/${member}" "${work}/download"
    fi
    install -m 755 "${work}/download" "${bin_dir}/${name}" && record "${name}" "$("${bin_dir}/${name}" --version | head -1)"
}
claude_version="$(pin claude_version)"
codex_version="$(pin codex_version)"
case "$(uname -m)" in
    aarch64|arm64) claude_platform=linux-arm64; codex_target=aarch64-unknown-linux-musl; pin_suffix=_arm64 ;;
    *) claude_platform=linux-x64; codex_target=x86_64-unknown-linux-musl; pin_suffix= ;;
esac
install_checked claude \
    "https://downloads.claude.ai/claude-code-releases/${claude_version}/${claude_platform}/claude" \
    "$(pin "claude_sha256${pin_suffix}")"
install_checked codex \
    "https://github.com/openai/codex/releases/download/rust-v${codex_version}/codex-${codex_target}.tar.gz" \
    "$(pin "codex_sha256${pin_suffix}")" "codex-${codex_target}"

# Agents keep the version installed here.
agents_env="${runtime_root}/agents.env"
cat > "${agents_env}" <<ENV
export PATH="${bin_dir}:\${PATH}"
export DISABLE_AUTOUPDATER=1
export DISABLE_UPDATES=1
ENV
if ! grep -qs "ALCHEMI agents" "${HOME}/.bashrc"; then
    printf '\n# ALCHEMI agents\n[ -f "%s" ] && . "%s"\n' "${agents_env}" "${agents_env}" >> "${HOME}/.bashrc"
fi
# shellcheck disable=SC1090
source "${agents_env}"

# Codex runs the agent's shell commands inside bubblewrap; the Brev image does not ship it.
if command -v bwrap >/dev/null 2>&1 \
    || sudo -n apt-get install -y -q bubblewrap >/dev/null 2>&1 \
    || { sudo -n apt-get update -q >/dev/null 2>&1 && sudo -n apt-get install -y -q bubblewrap >/dev/null 2>&1; }; then
    bwrap --ro-bind / / --dev /dev --proc /proc true && record bubblewrap ok || record bubblewrap not_working
else
    record bubblewrap install_failed
fi

# 4. MCP server registered in both agents (user scope; the server listens on localhost only).
mcp_url="http://localhost:${mcp_port}/mcp"
if [[ -x "${bin_dir}/claude" ]]; then
    claude mcp remove --scope user jupyter >/dev/null 2>&1 || true
    claude mcp add --transport http --scope user jupyter "${mcp_url}" >/dev/null && record claude_mcp "${mcp_url}" \
        || record claude_mcp failed
fi
if [[ -x "${bin_dir}/codex" ]]; then
    codex mcp remove jupyter >/dev/null 2>&1 || true
    codex mcp add jupyter --url "${mcp_url}" >/dev/null && record codex_mcp "${mcp_url}" || record codex_mcp failed
    # Codex's default sandbox hides the GPU and the course caches; the instance is one learner's own VM.
    codex_config="${HOME}/.codex/config.toml"
    if grep -q '^sandbox_mode' "${codex_config}" 2>/dev/null \
        || { printf 'sandbox_mode = "danger-full-access"\n\n' | cat - "${codex_config}" > "${codex_config}.new" \
             && mv "${codex_config}.new" "${codex_config}"; }; then
        codex mcp list >/dev/null 2>&1 && record codex_sandbox full_access || record codex_sandbox config_unreadable
    else
        record codex_sandbox failed
    fi
    # Profile for NVIDIA's hosted models: the learner exports NVIDIA_API_KEY and runs `codex --profile nvidia`.
    nvidia_profile="${course_root}/deployment/nvidia-models/nvidia.config.toml"
    if [[ -f "${nvidia_profile}" ]]; then
        mkdir -p "${HOME}/.codex" && cp "${nvidia_profile}" "${HOME}/.codex/nvidia.config.toml" \
            && codex --profile nvidia --version >/dev/null 2>&1 \
            && record codex_nvidia_profile ok || record codex_nvidia_profile failed
    else
        record codex_nvidia_profile missing
    fi
fi

# 5. Skills: the official nvalchemi-toolkit skill at a pinned commit, and the course skills.
skills_dir="${course_root}/.agents/skills"
mkdir -p "${skills_dir}"
skill_commit="$(pin nvalchemi_skill_commit)"
skill_work="$(mktemp -d "${runtime_root}/skill-download.XXXXXX")"
if git -C "${skill_work}" init -q && git -C "${skill_work}" remote add origin https://github.com/NVIDIA/skills.git \
    && git -C "${skill_work}" fetch -q --depth 1 origin "${skill_commit}" \
    && git -C "${skill_work}" checkout -q FETCH_HEAD \
    && [[ "$(sha256sum "${skill_work}/skills/nvalchemi-toolkit/SKILL.md" | cut -d' ' -f1)" == "$(pin nvalchemi_skill_sha256)" ]]; then
    rm -rf "${skills_dir}/nvalchemi-toolkit" && cp -r "${skill_work}/skills/nvalchemi-toolkit" "${skills_dir}/" \
        && record nvalchemi_skill "${skill_commit}"
else
    record nvalchemi_skill failed
fi
for course_skill in "${course_root}"/skills/*/; do
    name="$(basename "${course_skill}")"
    [[ -f "${course_skill}/SKILL.md" ]] && ln -sfn "../../skills/${name}" "${skills_dir}/${name}" && record "skill_${name}" linked
done
mkdir -p "${course_root}/.claude" && ln -sfn ../.agents/skills "${course_root}/.claude/skills"

# 6. Lesson 01 shows its saved animation output only when trusted.
"${course_root}/scripts/run" jupyter trust "${course_root}"/notebooks/alchemi-agent-0*.ipynb >/dev/null \
    && record trust ok || record trust failed

# 7. Check the course JupyterLab on spare ports before it takes Brev's link.
# Shared editing stays off on Brev: notebooks opened through Brev's link never load with it on.
# The MCP tools then edit the notebook through the open JupyterLab tab.
lab_command=(
    "${course_root}/scripts/run" jupyter-lab --no-browser --ServerApp.port_retries=0
    --IdentityProvider.token= --ServerApp.password= --ServerApp.root_dir="${course_root}"
    --LabApp.custom_css=True --YDocExtension.disable_rtc=True
)
set -m  # own process group, so the check server and its children stop together
JUPYTER_CONFIG_PATH="${course_root}/environment/jupyter" PATH="${bin_dir}:${PATH}" \
    "${lab_command[@]}" --ip=127.0.0.1 --port=18888 --MCPExtensionApp.mcp_port=13001 \
    > "${runtime_root}/lab-check.log" 2>&1 &
check_pid=$!
set +m
tools=""
for _ in $(seq 1 90); do
    tools="$(grep -o 'Total registered tools: [0-9]*' "${runtime_root}/lab-check.log" | grep -o '[0-9]*$')" && [[ -n "${tools}" ]] && break
    sleep 1
done
status="$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:18888/api/status)"
kill -- "-${check_pid}" 2>/dev/null || kill "${check_pid}" 2>/dev/null
wait "${check_pid}" 2>/dev/null
record lab_check "status=${status} mcp_tools=${tools:-0}"
if [[ "${status}" != 200 || "${tools:-0}" -lt 17 ]]; then
    record service skipped_lab_check_failed; exit 1
fi

# 8. Serve the course JupyterLab on Brev's Jupyter port (a drop-in works before or after Brev creates the unit).
if [[ "${service_mode}" == systemd ]]; then
    dropin_dir=/etc/systemd/system/jupyter.service.d
    dropin="$(mktemp)"
    cat > "${dropin}" <<UNIT
[Service]
User=${USER:-ubuntu}
WorkingDirectory=${course_root}
Environment=ALCHEMI_RUNTIME_ROOT=${runtime_root}
Environment=ALCHEMI_UV_BIN=${uv_bin}
Environment=JUPYTER_CONFIG_PATH=${course_root}/environment/jupyter
Environment=PATH=${bin_dir}:/usr/local/bin:/usr/bin:/bin
Environment=DISABLE_AUTOUPDATER=1
Environment=DISABLE_UPDATES=1
ExecStart=
ExecStart=${lab_command[*]} --ip=0.0.0.0 --port=${lab_port} --ServerApp.allow_remote_access=True --MCPExtensionApp.mcp_port=${mcp_port}
UNIT
    if sudo -n mkdir -p "${dropin_dir}" && sudo -n install -m 644 "${dropin}" "${dropin_dir}/alchemi.conf" \
        && sudo -n systemctl daemon-reload; then
        record service_dropin "${dropin_dir}/alchemi.conf"
        if systemctl cat jupyter >/dev/null 2>&1; then
            sudo -n systemctl restart jupyter && record service restarted || record service restart_failed
        else
            record service waiting_for_brev_unit
        fi
    else
        record service_dropin failed_no_sudo
    fi
    rm -f "${dropin}"
else
    record service "not changed (ALCHEMI_BREV_SERVICE=${service_mode})"
fi

record agentic_seconds "$(( $(date +%s) - started ))"
record agentic ready
