# RoboTwin 2.0 Setup

This directory prepares the RoboTwin 2.0 environment used by `scripts/robotwin/` and collects the evaluation and training seeds. LIBERO needs nothing from here.

The RoboTwin tree used for training is generated inside this repository at `verl/utils/envs/robotwin2/`, which is git-ignored except for `seeds/`. The seed lists used in our experiments are already committed, so you only need Sections 1–3 to train; Section 4 is for re-collecting or auditing seeds.

## 1. Install RoboTwin 2.0

Install the base environment from the main [README](../README.md#-1-installation) first, then install RoboTwin into the same `reopd` environment with our install script and requirements.

```bash
sudo apt install libvulkan1 mesa-vulkan-drivers vulkan-tools

git clone https://github.com/RoboTwin-Platform/RoboTwin.git
cd RoboTwin
git checkout 958a6d2910a0262f5531fcdeb7fffae4184bb586   # version our environment was built from
cp /path/to/ReOPD/setup/robotwin_install.sh script/_install.sh
cp /path/to/ReOPD/setup/robotwin_requirements.txt script/requirements.txt
```

Install the CUDA compiler into the environment and run the script. `REPAIR_ROOT` is the OIDN download cache (Section 3), usually `ReOPD/setup`.

```bash
conda activate reopd
# Hopper (sm_90), CUDA 12.4
conda install -n reopd -c nvidia cuda-nvcc=12.4 cuda-libraries-dev=12.4 -y
# Blackwell (sm_120), CUDA 12.8: cuda-nvcc=12.8.93 cuda-libraries-dev=12.8

export CUDA_HOME="$CONDA_PREFIX"
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CONDA_PREFIX/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

REPAIR_ROOT=/path/to/ReOPD/setup TORCH_CUDA_ARCH_LIST=9.0 bash script/_install.sh
# Blackwell: REPAIR_ROOT=/path/to/ReOPD/setup TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=16 bash script/_install.sh
```

Then download the RoboTwin assets (`background_texture`, `embodiments` and `objects` from the Hugging Face dataset `TianxingChen/RoboTwin2.0`, about 16 GB unpacked) from the RoboTwin root:

```bash
bash script/_download_assets.sh
```

## 2. Prepare the in-repo RoboTwin tree

`robotwin_copy.sh` builds `verl/utils/envs/robotwin2/` from the installed RoboTwin and the RoboTwin overlay of [SimpleVLA-RL](https://github.com/PRIME-RL/SimpleVLA-RL) (`modified_codes/robotwin2`). It
1. copies the base RoboTwin (including assets) and applies the SimpleVLA-RL overlay;
2. patches `put_bottles_dustbin` (sampling limits are copied per call so the table offset cannot accumulate across episodes, and failed grasp plans reject the seed instead of crashing);
3. installs our Curobo planner patch for seed collection (`setup/planner.py` becomes `planner_curobo.py`; the MPLib `planner.py` from SimpleVLA-RL is kept for rollouts);
4. resolves the embodiment asset paths, and applies `ppu/patch_robotwin_runtime.py` (open3d is imported only when point clouds are saved; the ray-tracing switch it adds stays off unless `ROBOTWIN_DISABLE_RAY_TRACING=1`);
5. checks the robot configs.

Run it from the repository root:

```bash
git clone https://github.com/PRIME-RL/SimpleVLA-RL.git /path/to/SimpleVLA-RL
git -C /path/to/SimpleVLA-RL checkout 7c51662df27b586f9e8a1ab35fcf849f2b8852f9

# Check the sources, planner patches and Piper configs without copying.
bash setup/robotwin_copy.sh --check-only /path/to/RoboTwin /path/to/SimpleVLA-RL/modified_codes/robotwin2
bash setup/robotwin_copy.sh /path/to/RoboTwin /path/to/SimpleVLA-RL/modified_codes/robotwin2

# Check the prepared environment.
bash setup/robotwin_precollect_seeds.sh --check-only
```

To refresh only the task configs of an already prepared tree (assets, planners and seed lists are kept), use `--config-only` instead of the full copy. Both modes check that `demo_clean.yml` and `demo_randomized.yml` use `embodiment: [piper, piper, 0.6]`, `collect_wrist_camera: false` and `endpose: false`. The launchers set `ROBOT_PLATFORM=ALOHA` and `twin2_task_config=demo_randomized`; `ALOHA` selects the action constants, while the robot itself is defined by these YAML files.

## 3. OIDN

SAPIEN 3.0.0b1 ships OIDN 2.0.1, which supports Hopper (sm_90) but not Blackwell (sm_120); Blackwell needs OIDN ≥ 2.3.3 ([version history](https://www.openimagedenoise.org/#version-history)). `robotwin_install.sh` replaces the native OIDN core, runtime and CUDA plugin loaded by SAPIEN with 2.3.3; installing the Python OIDN package alone does not replace them. The full install in Section 1 already does this. To install only OIDN into an existing environment:

```bash
conda activate reopd
REPAIR_ROOT=/path/to/ReOPD/setup bash setup/robotwin_install.sh --oidn-only
```

Downloads are cached in `$REPAIR_ROOT/oidn/`. A correct installation is skipped, and the replaced libraries are kept in SAPIEN's `oidn_before_2_3_3/`.

## 4. Seed collection

Training and evaluation use the seed lists in `verl/utils/envs/robotwin2/seeds/robotwin2_{train,eval}_seeds.json` (override with `ROBOTWIN_TRAIN_SEEDS_FILE` / `ROBOTWIN_EVAL_SEEDS_FILE`).

**Acceptance.** A seed is accepted only if it passes all three checks:

1. **RL check.** The RL environment wrapper initializes the scene. The first RGB frame, and the frame after one 25-step action chunk, must be non-constant images.
2. **Expert check.** This follows SimpleVLA-RL: `setup_demo(now_ep_num=seed, seed=seed, is_test=True)`, then `play_once()`, then `plan_success and check_success()`.
3. **Scene match.** Both checks must see the same object poses, clutter and background.

Unstable scenes are rejected. CUDA, Vulkan, dependency or worker errors stop the run instead of rejecting the seed.

Seeds come from fixed ranges (inclusive):

| Split | Range | Seeds per task |
| --- | --- | --- |
| train | `100000–200000` | 1000 |
| eval | `100000000–100100000` | 160 |

**Modes.** Each call handles one split.

| Mode | What it does | Writes the JSON |
| --- | --- | --- |
| default | Keeps the stored seeds and adds accepted seeds up to the target. | yes |
| `--overwrite` | Re-collects the task from scratch. | yes, after a backup |
| `--repair` | Reruns the RL check on stored seeds (their expert check passed at collection) and replaces failures with newly accepted seeds. Before publishing, it replays every seed through the RL check in reverse order. If any step fails, nothing is written. | yes, after a backup |
| `--check` | Runs all three checks on every stored seed. | no |

Two options support long runs:
- `--report-file FILE` logs every result, with the failure reason, as JSONL.
- `--resume-report` reuses the finished checks in that file after an interruption, provided the code, configs, assets and input seeds are unchanged.

```bash
# Check every stored eval seed; --num-gpus 0 uses every visible GPU.
bash setup/robotwin_precollect_seeds.sh --tasks all --num-gpus 0 --data-split eval --check

# Fill a task up to its target.
bash setup/robotwin_precollect_seeds.sh --tasks lift_pot --num-gpus 8 --data-split train

# Repair a stored list.
bash setup/robotwin_precollect_seeds.sh --tasks put_bottles_dustbin --num-gpus 8 --data-split train \
  --repair --report-file /tmp/dustbin_train_checks.jsonl
```

The RL check runs one environment per process. To also test a published list the way RL training batches environments (process and thread environments mixed), run:

```bash
python setup/robotwin_validate_rl_seeds.py --task put_bottles_dustbin \
  --seed-dir verl/utils/envs/robotwin2/seeds --output-dir /tmp/dustbin_rl_batch --gpus 0 1 2 3 4 5 6 7
```

Other settings:
- `--workers-per-gpu` sets the workers per GPU in each of the RL and expert pools (default 2).
- `--seed-dir DIR` stages results in another directory.
- `--dry-run` prints the planned work.
- The collector sets `ROBOTWIN_CUROBO_LBFGS=0`, which disables the fused LBFGS kernel and CUDA graphs for hardware compatibility.
- It uses the `python` of the active environment; set `ROBOTWIN_PYTHON` for another interpreter.
