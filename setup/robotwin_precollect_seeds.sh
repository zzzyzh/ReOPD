#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PREFILTER_SCRIPT="${SCRIPT_DIR}/robotwin_precollect_seeds.py"
# Python of the reopd environment (default: python of the active environment).
PYTHON_BIN="${ROBOTWIN_PYTHON:-$(command -v python || true)}"
ROBOTWIN_ROOT="${REPO_ROOT}/verl/utils/envs/robotwin2"
SEED_DIR="${ROBOTWIN_ROOT}/seeds"
ROBOT_DIR="${ROBOTWIN_ROOT}/envs/robot"
RENDER_SETUP_DIR="${ROBOTWIN_ROOT}/../../../../setup"

usage() {
    cat <<'EOF'
Usage:
  bash setup/robotwin_precollect_seeds.sh --check-only
  bash setup/robotwin_precollect_seeds.sh --tasks TASK [TASK ...] [OPTIONS]

A seed is accepted when it passes the RL check (initialization, RGB, one action chunk),
the expert check (plan_success and check_success) and the scene match between the two.

Modes:
  default       Keep existing seeds and add accepted seeds up to the target.
  --overwrite   Back up the split JSON and recollect the selected tasks from scratch.
  --repair      Rerun the RL check on existing seeds, replace failures with accepted seeds,
                replay all seeds in reverse order, then back up and publish.
  --check       Run all checks on every stored seed; changes no file.

Options:
  --data-split {train,eval}  train target=1000; eval target=160
  --num-gpus N              0 uses all visible GPUs (default: 0)
  --workers-per-gpu N       Workers per GPU in each RL/expert pool (default: 2)
  --seed-dir DIR            Use a separate directory for staged seed results
  --report-file FILE        Append per-seed scene, RGB and failure evidence as JSONL
  --resume-report           Reuse completed checks in that report after interruption
  --dry-run                 Print resolved work without changing files

Examples:
  bash setup/robotwin_precollect_seeds.sh \
    --tasks lift_pot --num-gpus 0 --data-split train

  bash setup/robotwin_precollect_seeds.sh \
    --tasks all --num-gpus 0 --workers-per-gpu 8 --data-split eval --check

  bash setup/robotwin_precollect_seeds.sh \
    --tasks lift_pot --num-gpus 0 --data-split train --overwrite
EOF
}

require_file() {
    if [[ ! -f "$1" ]]; then
        echo "Missing required file: $1" >&2
        exit 1
    fi
}

require_dir() {
    if [[ ! -d "$1" ]]; then
        echo "Missing required directory: $1" >&2
        exit 1
    fi
}

require_file "${PREFILTER_SCRIPT}"
require_file "${ROBOT_DIR}/planner.py"
require_file "${ROBOT_DIR}/robot.py"
require_file "${ROBOT_DIR}/planner_curobo.py"
require_file "${ROBOT_DIR}/robot_curobo.py"
require_file "${ROBOTWIN_ROOT}/task_config/demo_randomized.yml"
require_file "${RENDER_SETUP_DIR}/nvidia_vulkan_icd.json"
require_file "${RENDER_SETUP_DIR}/nvidia_egl_vendor.json"
require_dir "${SEED_DIR}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Configured reopd Python is not executable: ${PYTHON_BIN}" >&2
    exit 1
fi
if ! PYTHONWARNINGS=ignore "${PYTHON_BIN}" -c 'import torch, sapien, yaml'; then
    echo "The reopd environment cannot import torch, sapien, and yaml: ${PYTHON_BIN}" >&2
    exit 1
fi
if ! grep -q "_patch_lbfgs_for_sm90" "${ROBOT_DIR}/planner_curobo.py"; then
    echo "The Curobo planner is missing the required H20/SM90 workaround." >&2
    exit 1
fi

if [[ "${1:-}" == "--check-only" ]]; then
    echo "RoboTwin seed prefilter inputs are ready."
    echo "  python:      ${PYTHON_BIN}"
    echo "  environment: ${ROBOTWIN_ROOT}"
    echo "  collector:   ${PREFILTER_SCRIPT}"
    echo "  seed output: ${SEED_DIR}"
    exit 0
fi
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    "${PYTHON_BIN}" "${PREFILTER_SCRIPT}" --help
    exit 0
fi
if [[ "$#" -eq 0 ]]; then
    usage >&2
    exit 2
fi

echo "Using Curobo planner for seed collection."

export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
export PYTHONPATH="${ROBOTWIN_ROOT}:${ROBOTWIN_ROOT}/description/utils:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export ROBOT_PLATFORM=ALOHA
export ROBOTWIN_CUROBO_LBFGS=0
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export USE_TF=0 USE_FLAX=0
export PYOPENGL_PLATFORM=egl
export VK_ICD_FILENAMES="${RENDER_SETUP_DIR}/nvidia_vulkan_icd.json"
export __EGL_VENDOR_LIBRARY_FILENAMES="${RENDER_SETUP_DIR}/nvidia_egl_vendor.json"

"${PYTHON_BIN}" -u "${PREFILTER_SCRIPT}" \
    --robotwin-root "${ROBOTWIN_ROOT}" --seed-dir "${SEED_DIR}" "$@"
