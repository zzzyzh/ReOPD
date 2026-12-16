#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CHECK_ONLY=0
CONFIG_ONLY=0
POSITIONAL=()
for arg in "$@"; do
    case "${arg}" in
        --check-only)
            CHECK_ONLY=1
            ;;
        --config-only)
            CONFIG_ONLY=1
            ;;
        -h|--help)
            echo "Usage: bash setup/robotwin_copy.sh [--check-only] [--config-only] ROBOTWIN_ROOT SIMPLEVLA_PATCH_ROOT"
            echo "  ROBOTWIN_ROOT         installed RoboTwin 2.0 checkout (with assets/)"
            echo "  SIMPLEVLA_PATCH_ROOT  SimpleVLA-RL modified_codes/robotwin2 overlay"
            echo "  --config-only  Update demo_clean/demo_randomized in an already prepared environment."
            exit 0
            ;;
        --*)
            echo "Unknown option: ${arg}" >&2
            exit 2
            ;;
        *)
            POSITIONAL+=("${arg}")
            ;;
    esac
done
if (( ${#POSITIONAL[@]} != 2 )); then
    echo "Expected two positional arguments: ROBOTWIN_ROOT SIMPLEVLA_PATCH_ROOT (see --help)." >&2
    exit 2
fi

ROBOTWIN_ROOT="${POSITIONAL[0]}"
MODIFIED_ROOT="${POSITIONAL[1]}"
TARGET_ROOT="${ROBOTWIN_TARGET:-${REPO_ROOT}/verl/utils/envs/robotwin2}"
PYTHON_BIN="${ROBOTWIN_PYTHON:-python}"
CUROBO_PLANNER="${SCRIPT_DIR}/planner.py"
# Idempotent runtime patches: optional open3d imports and a ray-tracing switch
# that is inactive unless ROBOTWIN_DISABLE_RAY_TRACING=1.
RUNTIME_PATCH="${REPO_ROOT}/ppu/patch_robotwin_runtime.py"

require_dir() {
    if [[ ! -d "$1" ]]; then
        echo "Missing required directory: $1" >&2
        exit 1
    fi
}

require_file() {
    if [[ ! -f "$1" ]]; then
        echo "Missing required file: $1" >&2
        exit 1
    fi
}

validate_task_configs() {
    "${PYTHON_BIN}" - "$1" <<'CONFIG_PY'
from pathlib import Path
import sys
import yaml

config_dir = Path(sys.argv[1])
for name in ("demo_clean", "demo_randomized"):
    path = config_dir / f"{name}.yml"
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if config.get("embodiment") != ["piper", "piper", 0.6]:
        raise SystemExit(f"Expected [piper, piper, 0.6] in {path}")
    if config.get("camera", {}).get("collect_wrist_camera") is not False:
        raise SystemExit(f"Expected collect_wrist_camera=false in {path}")
    if config.get("data_type", {}).get("endpose") is not False:
        raise SystemExit(f"Expected endpose=false in {path}")
print(f"Piper task configs verified: {config_dir}")
CONFIG_PY
}

# Fixes envs/put_bottles_dustbin.py of the SimpleVLA-RL overlay. A source that already has them is left unchanged.
patch_put_bottles_dustbin() {
    "${PYTHON_BIN}" - "$1" <<'DUSTBIN_PY'
from pathlib import Path
import sys

task = Path(sys.argv[1])


def patch(path, old, new):
    text = path.read_text()
    if new in text:
        return
    if text.count(old) != 1:
        raise SystemExit(f"Expected source pattern missing: {path}")
    path.write_text(text.replace(old, new))


# Base_Task.get_cluttered_table adds the table offset to its default xlim/ylim lists in place, and
# Python shares those defaults between calls. Of the 12 tasks we use, only this one has a non-zero
# offset (0.3 m), so its clutter area would drift further with every episode in a worker. Pass
# fresh limits on each call.
patch(task,
    '        super()._init_task_env_(table_xy_bias=[0.3, 0], **kwags)\n'
    '\n',
    '        super()._init_task_env_(table_xy_bias=[0.3, 0], **kwags)\n'
    '\n'
    '    def get_cluttered_table(self, cluttered_numbers=10, xlim=None, ylim=None, zlim=None):\n'
    '        # PATCH (put_bottles_dustbin only): the parent mutates sampling limits in place.\n'
    "        # Copy limits per call so the task's 0.3 m table offset cannot accumulate\n"
    '        # across episodes or environment instances in the same worker process.\n'
    '        return super().get_cluttered_table(\n'
    '            cluttered_numbers=cluttered_numbers,\n'
    '            xlim=list((-0.59, 0.59) if xlim is None else xlim),\n'
    '            ylim=list((-0.34, 0.34) if ylim is None else ylim),\n'
    '            zlim=list((0.741,) if zlim is None else zlim),\n'
    '        )\n'
    '\n')
# After a failed plan, grasp_actor returns (None, []). The expert then indexes that empty action
# list and crashes. Reject the seed through plan_success instead.
patch(task,
    '                right_action = self.grasp_actor(bottle, arm_tag=arm_tag, pre_grasp_dis=0.1)\n',
    '                right_action = self.grasp_actor(bottle, arm_tag=arm_tag, pre_grasp_dis=0.1)\n'
    '                # PATCH (dustbin expert): an earlier failed plan returns no grasp actions.\n'
    '                # Reject this seed normally instead of indexing an empty action list.\n'
    '                if not self.plan_success or len(right_action[1]) < 2:\n'
    '                    self.plan_success = False\n'
    '                    return self.info\n')
patch(task,
    '                left_action = self.grasp_actor(bottle, arm_tag="left", pre_grasp_dis=0.1)\n',
    '                left_action = self.grasp_actor(bottle, arm_tag="left", pre_grasp_dis=0.1)\n'
    '                # PATCH (dustbin expert): an earlier failed plan returns no grasp actions.\n'
    '                # Reject this seed normally instead of indexing an empty action list.\n'
    '                if not self.plan_success or len(left_action[1]) < 2:\n'
    '                    self.plan_success = False\n'
    '                    return self.info\n')
DUSTBIN_PY
}

require_dir "${ROBOTWIN_ROOT}"
require_dir "${ROBOTWIN_ROOT}/assets"
require_dir "${ROBOTWIN_ROOT}/envs"
require_dir "${MODIFIED_ROOT}"
require_file "${ROBOTWIN_ROOT}/envs/robot/planner.py"
require_file "${ROBOTWIN_ROOT}/envs/robot/robot.py"
require_file "${MODIFIED_ROOT}/envs/_base_task.py"
require_file "${MODIFIED_ROOT}/envs/robot/planner.py"
require_file "${CUROBO_PLANNER}"
require_file "${RUNTIME_PATCH}"
validate_task_configs "${MODIFIED_ROOT}/task_config"

if (( CONFIG_ONLY )); then
    require_dir "${TARGET_ROOT}/task_config"
    require_file "${TARGET_ROOT}/assets/embodiments/piper/config.yml"
fi

if ! grep -q "_patch_lbfgs_for_sm90" "${CUROBO_PLANNER}"; then
    echo "setup/planner.py is missing the required SM90 workaround." >&2
    exit 1
fi

if [[ -f "${ROBOTWIN_ROOT}/envs/curobo/src/curobo/geom/sdf/world_mesh.py" ]] && \
   ! grep -q "wp.device_from_torch" "${ROBOTWIN_ROOT}/envs/curobo/src/curobo/geom/sdf/world_mesh.py"; then
    echo "The source Curobo checkout is missing the H20 Warp device patch." >&2
    exit 1
fi

TASK_PATCH_COUNT="$(find "${MODIFIED_ROOT}/envs" -maxdepth 1 -type f -name '*.py' ! -name '_base_task.py' | wc -l)"
if (( TASK_PATCH_COUNT < 21 )); then
    echo "Expected at least 21 task patches, found ${TASK_PATCH_COUNT}." >&2
    exit 1
fi

if (( CHECK_ONLY )); then
    echo "RoboTwin copy inputs are ready."
    echo "  source: ${ROBOTWIN_ROOT}"
    echo "  patch:  ${MODIFIED_ROOT}"
    echo "  curobo: ${CUROBO_PLANNER}"
    echo "  target: ${TARGET_ROOT}"
    exit 0
fi

if (( CONFIG_ONLY )); then
    for task_config in demo_clean demo_randomized; do
        cp -f "${MODIFIED_ROOT}/task_config/${task_config}.yml" \
            "${TARGET_ROOT}/task_config/${task_config}.yml"
    done
    validate_task_configs "${TARGET_ROOT}/task_config"
    echo "RoboTwin task configs updated: ${TARGET_ROOT}"
    exit 0
fi

mkdir -p "${TARGET_ROOT}"

echo "[1/8] Removing stale generated entries (seeds are preserved)"
COPY_ENTRIES=(
    assets
    code_gen
    description
    envs
    policy
    script
    task_config
    LICENSE
    README.md
    collect_data.sh
)
for entry in "${COPY_ENTRIES[@]}"; do
    if [[ -e "${TARGET_ROOT}/${entry}" ]]; then
        rm -rf "${TARGET_ROOT:?}/${entry}"
    fi
done

echo "[2/8] Copying the installed RoboTwin tree (including assets)"
for entry in "${COPY_ENTRIES[@]}"; do
    if [[ -e "${ROBOTWIN_ROOT}/${entry}" ]]; then
        cp -rf "${ROBOTWIN_ROOT}/${entry}" "${TARGET_ROOT}/"
    fi
done

echo "[3/8] Applying the SimpleVLA-RL RoboTwin overlay"
cp -rf "${MODIFIED_ROOT}/." "${TARGET_ROOT}/"

echo "[4/8] Patching put_bottles_dustbin"
patch_put_bottles_dustbin "${TARGET_ROOT}/envs/put_bottles_dustbin.py"

echo "[5/8] Installing the H20/SM90 Curobo backup from setup/planner.py"
cp -f "${CUROBO_PLANNER}" \
    "${TARGET_ROOT}/envs/robot/planner_curobo.py"
cp -f "${ROBOTWIN_ROOT}/envs/robot/robot.py" \
    "${TARGET_ROOT}/envs/robot/robot_curobo.py"

echo "[6/8] Resolving embodiment asset paths"
(
    cd "${TARGET_ROOT}"
    "${PYTHON_BIN}" script/update_embodiment_config_path.py
)

echo "[7/8] Applying the reference asset cleanup"
if [[ -d "${TARGET_ROOT}/assets/objects/objaverse/pencil" ]]; then
    rm -rf "${TARGET_ROOT}/assets/objects/objaverse/pencil"
fi
# Download cache and archive metadata left by the asset download.
rm -rf "${TARGET_ROOT}/assets/.cache" "${TARGET_ROOT}/assets/__MACOSX"

echo "[8/8] Applying the runtime patches"
"${PYTHON_BIN}" "${RUNTIME_PATCH}" "${TARGET_ROOT}"

require_file "${TARGET_ROOT}/envs/lift_pot.py"
require_file "${TARGET_ROOT}/assets/objects/objaverse/list.json"
require_file "${TARGET_ROOT}/task_config/demo_randomized.yml"
validate_task_configs "${TARGET_ROOT}/task_config"

if ! grep -q "_patch_lbfgs_for_sm90" "${TARGET_ROOT}/envs/robot/planner_curobo.py"; then
    echo "SM90 verification failed after copy." >&2
    exit 1
fi

echo "RoboTwin preparation complete: ${TARGET_ROOT}"
echo "The generated tree is ignored by Git except for seeds/."
