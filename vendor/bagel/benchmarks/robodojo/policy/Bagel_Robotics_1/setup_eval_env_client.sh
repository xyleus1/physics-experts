#!/bin/bash
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
env_gpu_id=${7}
eval_env_conda_env=${8}
additional_info=${9}
policy_server_port=${10}
policy_server_ip=${11:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

echo "[CLIENT] policy=${policy_name}, task=${task_name}, server=${policy_server_ip}:${policy_server_port}"

if [[ -n "${PHYSICS_EXPERT_COLLECT_CONFIG:-}" || -n "${BAGEL_PHYSICS_EVAL_DIR:-}" ]]; then
    if [[ "${EVAL_ENV_TYPE:-sim}" != "sim" || "${bench_name}" != "RoboDojo" ]]; then
        echo "[CLIENT] Research collection and evaluation require the RoboDojo simulator" >&2
        exit 2
    fi
    if [[ -x "${eval_env_conda_env}/bin/python" && ! -d "${eval_env_conda_env}/conda-meta" ]]; then
        sim_python="$(cd "${eval_env_conda_env}" && pwd)/bin/python"
    else
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate "${eval_env_conda_env}"
        sim_python="$(command -v python)"
    fi
    export PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
    export CUDA_VISIBLE_DEVICES="${env_gpu_id}"
    cd "${BENCH_ROOT}"
    exec "${sim_python}" "${SCRIPT_DIR}/research_sim_client.py" \
        --task_name "${task_name}" --env_cfg_type "${env_cfg_type}" --num_envs 1 \
        --device_id "${env_gpu_id}" --policy_name "${policy_name}" --port "${policy_server_port}" \
        --host "${policy_server_ip}" --protocol ws --additional_info "${additional_info},physics_research" \
        --seed "${seed}" --enable_cameras --headless \
        --kit_args="--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
fi

if [[ "${EVAL_ENV_TYPE:-sim}" == "debug" && -x "${eval_env_conda_env}/bin/python" ]]; then
    export PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
    exec "${eval_env_conda_env}/bin/python" "${UTILS_DIR}/debug_env_client.py" \
        --bench_name "${bench_name}" --task_name "${task_name}" \
        --env_cfg_type "${env_cfg_type}" --policy_name "${policy_name}" \
        --protocol ws --host "${policy_server_ip}" --port "${policy_server_port}" \
        --eval_batch false --eval_episode_num "${DEBUG_EVAL_EPISODES:-1}"
fi

bash "${UTILS_DIR}/setup_env_client.sh" \
    "${UTILS_DIR}" \
    "${yaml_file}" \
    "${eval_env_conda_env}" \
    "${policy_server_port}" \
    "${bench_name}" \
    "${task_name}" \
    "${env_cfg_type}" \
    "${policy_name}" \
    "${additional_info}" \
    "${BENCH_ROOT}" \
    "${seed}" \
    "${env_gpu_id}" \
    "${policy_server_ip}"
