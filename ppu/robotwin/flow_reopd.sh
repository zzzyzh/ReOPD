#!/bin/bash

# Qwen Flow RoboTwin 2.0 ReOPD training script for verl.trainer.main_reopd.
#
# Usage:
#   bash ppu/robotwin/flow_reopd.sh STUDENT_MODEL TEACHER_MODEL DATASET_NAME \
#        STUDENT_MODEL_PATH TEACHER_MODEL_PATH
#
# Positional args (all required):
#   $1  STUDENT_MODEL          : qwen3vl-4b | qwen3vl-4b_1b
#   $2  TEACHER_MODEL          : qwen3vl-4b
#   $3  DATASET_NAME           : robotwin2_<task>
#   $4  STUDENT_MODEL_PATH     : path to student Flow SFT checkpoint, usually ending with /tfmr
#   $5  TEACHER_MODEL_PATH     : path to teacher Flow checkpoint
#
# Training settings below the positional args are fixed in this file.
# Flow ReOPD is sample-only: the teacher credit is the teacher/snapshot log-ratio of each
# coordinate of the student's sampled SDE transition.
#
# A training checkpoint (training_config.yaml or trainer_state.pt) given as STUDENT_MODEL_PATH is
# resumed instead of starting a fresh run, unless VAL_ONLY=True below (evaluation only;
# the experiment name then gets _eval_<checkpoint dir name>).
#
# Required environment: PPU_VENV (PPU Python venv) and PPU_SWIFTSHADER_DIR (SwiftShader out/Release/Linux).
#
# Experiment name:
#   <TEACHER_MODEL>_<STUDENT_MODEL>_reopd_<DATASET_NAME>_...
#
# Example:
#   bash ppu/robotwin/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b robotwin2_lift_pot /path/student/tfmr /path/teacher

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ROBOTWIN_ROOT="${REPO_ROOT}/verl/utils/envs/robotwin2"
: "${PPU_VENV:?set PPU_VENV to the PPU Python venv}"
PPU_PYTHON="${PPU_PYTHON:-${PPU_VENV}/bin/python}"
PPU_RUNTIME_ROOT="${PPU_RUNTIME_ROOT:-/tmp/reopd-ppu-runtime}"
: "${PPU_SWIFTSHADER_DIR:?set PPU_SWIFTSHADER_DIR to the SwiftShader build dir (out/Release/Linux)}"
PPU_SWIFTSHADER_ICD="${PPU_SWIFTSHADER_ICD:-${PPU_SWIFTSHADER_DIR}/vk_swiftshader_icd.json}"
PPU_SWIFTSHADER_LIBRARY="${PPU_SWIFTSHADER_LIBRARY:-${PPU_SWIFTSHADER_DIR}/libvk_swiftshader.so}"
PPU_MESA_EGL_VENDOR="${PPU_MESA_EGL_VENDOR:-/usr/share/glvnd/egl_vendor.d/50_mesa.json}"

"$PPU_PYTHON" "${REPO_ROOT}/ppu/patch_robotwin_runtime.py" "$ROBOTWIN_ROOT"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export PATH="${PPU_VENV}/bin:${PATH}"
export TRAIN_SEED=0
export PYTHONHASHSEED="$TRAIN_SEED"
export PYTHONPATH="${ROBOTWIN_ROOT}:${ROBOTWIN_ROOT}/description/utils:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PPU_RUNTIME_ROOT}/cache}"
export HF_HOME="${HF_HOME:-${PPU_RUNTIME_ROOT}/huggingface}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${PPU_RUNTIME_ROOT}/matplotlib}"
export TMPDIR="${TMPDIR:-${PPU_RUNTIME_ROOT}/tmp}"
export RAY_TMPDIR="${RAY_TMPDIR:-${PPU_RUNTIME_ROOT}/ray}"
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$MPLCONFIGDIR" "$TMPDIR" "$RAY_TMPDIR"

export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export VK_ICD_FILENAMES="$PPU_SWIFTSHADER_ICD"
export __EGL_VENDOR_LIBRARY_FILENAMES="$PPU_MESA_EGL_VENDOR"
export ROBOTWIN_DISABLE_RAY_TRACING="${ROBOTWIN_DISABLE_RAY_TRACING:-1}"
export ROBOTWIN_STEP_TIMEOUT_SECONDS="${ROBOTWIN_STEP_TIMEOUT_SECONDS:-3600}"
export ROBOTWIN_CLEANUP_TIMEOUT_SECONDS="${ROBOTWIN_CLEANUP_TIMEOUT_SECONDS:-1200}"

export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_MIN_NCHANNELS="${NCCL_MIN_NCHANNELS:-16}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-PHB}"
export WANDB_BASE_URL=https://api.bandw.top
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"
export RAY_ENABLE_UV_RUN_RUNTIME_ENV="${RAY_ENABLE_UV_RUN_RUNTIME_ENV:-0}"
export RAY_OVERRIDE_NUM_GPUS="${RAY_OVERRIDE_NUM_GPUS:-8}"
export RAY_INCLUDE_DASHBOARD="${RAY_INCLUDE_DASHBOARD:-0}"

export ROBOT_PLATFORM=ALOHA
export HYDRA_FULL_ERROR=1

export ROBOTWIN_TRAIN_SEEDS_FILE="${ROBOTWIN_TRAIN_SEEDS_FILE:-${ROBOTWIN_ROOT}/seeds/robotwin2_train_seeds.json}"
export ROBOTWIN_EVAL_SEEDS_FILE="${ROBOTWIN_EVAL_SEEDS_FILE:-${ROBOTWIN_ROOT}/seeds/robotwin2_eval_seeds.json}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export USE_TF=0 USE_FLAX=0 PYTHONDONTWRITEBYTECODE=1
export RAY_USAGE_STATS_ENABLED=0 RAY_memory_monitor_refresh_ms=0

STUDENT_MODEL=$1
TEACHER_MODEL=$2
DATASET_NAME=$3
STUDENT_MODEL_PATH=$4
TEACHER_MODEL_PATH=$5

VAL_BEFORE_TRAIN=True
VAL_ONLY=False
SAVE_ROLLOUT_VIDEO=False

source "${REPO_ROOT}/ppu/run_resume_train.sh"
# VAL_ONLY=True evaluates the given checkpoint and never resumes it.
if [ "$VAL_ONLY" != "True" ]; then
    run_resume_train "$STUDENT_MODEL_PATH"
fi

if [ ! -d "$STUDENT_MODEL_PATH" ] || [ ! -d "$TEACHER_MODEL_PATH" ]; then
    echo "Student and teacher checkpoint directories are required." >&2
    exit 2
fi

GRAD_OFFLOAD=True
OPTIMIZER_OFFLOAD=True
FSDP_ACCUMULATION_NO_SYNC=True

BASE_DIR="${REPO_ROOT}/outputs/exps"

NUM_GPUS=8
NUM_NODES=1
# Keep launch paths absolute before selecting the renderer working directory.
BASE_DIR="$(realpath -m "$BASE_DIR")"
if [ -n "$STUDENT_MODEL_PATH" ]; then
    STUDENT_MODEL_PATH="$(realpath -m "$STUDENT_MODEL_PATH")"
fi
if [ -n "$TEACHER_MODEL_PATH" ]; then
    TEACHER_MODEL_PATH="$(realpath -m "$TEACHER_MODEL_PATH")"
fi
ALIGN_PATH="${REPO_ROOT}/ppu/runtime_env.json"

MODEL_NAME="qwen3_vl"
VLA_NAME="qwen-flow"
LR=1e-5
VALUE_HEAD_LR=1e-4

WEIGHT_DECAY=0
GRAD_CLIP=10
WARMUP_RATIO=0.02
ADAM_BETA2=0.95
ADAM_DTYPE=bf16
center_crop=True
case "$DATASET_NAME" in
    robotwin2_stack_bowls_two)
        max_prompt_length=115
        ;;
    robotwin2_blocks_ranking_rgb)
        max_prompt_length=130
        ;;
    robotwin2_put_bottles_dustbin)
        max_prompt_length=120
        ;;
    *)
        max_prompt_length=105
        ;;
esac
image_size=256

# RoboTwin uses five SDE denoising steps; ODE evaluation reuses that count.
# Keep these settings identical in RL, OPD and ReOPD teacher/student runs.
flow_num_steps=5
flow_noise_level=0.5
flow_sde_steps=2

bootstrap='none'
input_mode='ids'

# ---------------- RL hyper-parameters ----------------
# rollout.temperature does not act on Flow actions; ReOPD requires it to equal
# OPD_TEMPERATURE and TEACHER_TEMPERATURE, which Flow fixes at 1.
RL_TEMPERATURE=1.0
REWARD_COEF=5
USE_TASK_REWARDS=True           # task reward always stays in the RL/GAE branch
GAE_GAMMA=0.99
GAE_LAMBDA=0.95
VALUE_LOSS_WEIGHT=1.0

# ---------------- OPD hyper-parameters ----------------
OPD_TEMPERATURE=1.0
TEACHER_TEMPERATURE=1.0

# ---------------- ReOPD hyper-parameters ----------------
# The teacher value diagnostics (critic/values/*) are implemented for OFT teachers only.
TEACHER_VALUE=False
# w_opd goes from FUSION_START to FUSION_END over FUSION_EPOCHS outer updates (w_rl = 1 - w_opd)
# and crosses w_rl at 1/4 of them; after FUSION_EPOCHS the end weights are kept through TOTAL_EPOCHS.
FUSION_START=0.9
FUSION_END=0.1

value_choice='prompt_last'
attn_mode='separate'

# RL, OPD and ReOPD share this W&B project; the trainer sets the group to <DATASET_NAME>_<rl|opd|reopd>.
PROJECT_NAME="ReOPD-RoboTwin"

# RoboTwin checkpoints use 14 action coordinates and 25 steps per chunk.
action_token_len=14
action_chunks_len=25
max_response_length=350

val_micro_batch_size=16
val_batch_size=256
train_batch_size=512
n_samples=1
micro_batch_size=16
traj_mini_batch_size=8

clip_ratio_high=0.28
clip_ratio_low=0.2
accuracy_lower_bound=0
accuracy_upper_bound=1

TEST_FREQ=5
SAVE_FREQ=10
MAX_CKPTS=5
TOTAL_EPOCHS=500
case "$DATASET_NAME" in
    robotwin2_beat_block_hammer|robotwin2_move_can_pot|robotwin2_handover_block|\
    robotwin2_stack_bowls_two|robotwin2_blocks_ranking_rgb|robotwin2_put_bottles_dustbin)
        FUSION_EPOCHS=300
        ;;
    *)
        FUSION_EPOCHS=200
        ;;
esac
LR_HALF_STEP=-1

if [ "$(basename "$STUDENT_MODEL_PATH")" = "tfmr" ]; then
    DATA_STATUS="$(dirname "$STUDENT_MODEL_PATH")/stats_data.json"
else
    DATA_STATUS="${STUDENT_MODEL_PATH}/stats_data.json"
fi

EVAL_TAG=""
if [ "$VAL_ONLY" = "True" ]; then
    EVAL_TAG="_eval_$(basename "$STUDENT_MODEL_PATH")"
fi

EXPERIMENT_NAME="${TEACHER_MODEL}_${STUDENT_MODEL}_reopd_${DATASET_NAME}_s${flow_num_steps}_sde${flow_sde_steps}_eta${flow_noise_level}_epochs${TOTAL_EPOCHS}_fusion${FUSION_EPOCHS}_warmup${WARMUP_RATIO}_adam_${ADAM_BETA2//./_}_${ADAM_DTYPE}_lr${LR}_${VALUE_HEAD_LR}_clip${clip_ratio_high}_${clip_ratio_low}${EVAL_TAG}_1109"

# The run directory mirrors W&B: project / group / experiment.
EXPERIMENT_DIR="${BASE_DIR}/${PROJECT_NAME}/${DATASET_NAME}_reopd/${EXPERIMENT_NAME}"
MODEL_SAVE_DIR="${EXPERIMENT_DIR}/model_save"
OUTPUTS_DIR="${EXPERIMENT_DIR}/outputs"
ROLLOUT_DIR="${EXPERIMENT_DIR}/rollouts"
WANDB_DIR="${EXPERIMENT_DIR}/wandb"

mkdir -p "$MODEL_SAVE_DIR" "$OUTPUTS_DIR" "$WANDB_DIR"
if [ "$SAVE_ROLLOUT_VIDEO" = "True" ]; then
    mkdir -p "$ROLLOUT_DIR"
fi
export EXPERIMENT_DIR MODEL_SAVE_DIR OUTPUTS_DIR
export WANDB_DIR
export ROLLOUT_DIR

# SwiftShader reads SwiftShader.ini from the process working directory.
# Use a separate directory per launch so concurrent runs keep their settings.
PPU_SWIFTSHADER_THREADS=8
export ROBOTWIN_ENV_THREAD_WORKERS=16
PPU_RENDER_WORKDIR="$(mktemp -d "${PPU_RUNTIME_ROOT}/render.XXXXXX")" || exit 1
printf '[Processor]\nThreadCount=%s\n' "$PPU_SWIFTSHADER_THREADS" > "$PPU_RENDER_WORKDIR/SwiftShader.ini" || exit 1
cd "$PPU_RENDER_WORKDIR" || exit 1

"$PPU_PYTHON" -u -m verl.trainer.main_reopd \
    policy=flow \
    hydra.run.dir="$OUTPUTS_DIR" \
    verifier.reward_coef=$REWARD_COEF \
    data.task_suite_name=$DATASET_NAME \
    data.num_trials_per_task=1000 \
    data.n_samples=$n_samples \
    data.filter_accuracy=True \
    data.accuracy_lower_bound=$accuracy_lower_bound \
    data.accuracy_upper_bound=$accuracy_upper_bound \
    data.oversample_factor=1 \
    data.train_batch_size=$train_batch_size \
    data.val_batch_size=$val_batch_size \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$max_response_length \
    actor_rollout_ref.model.path="$STUDENT_MODEL_PATH" \
    actor_rollout_ref.model.vla=$VLA_NAME \
    actor_rollout_ref.model.model_name=$MODEL_NAME \
    actor_rollout_ref.model.action_mode=flow \
    actor_rollout_ref.model.input_model=$STUDENT_MODEL \
    actor_rollout_ref.model.action_token_len=$action_token_len \
    actor_rollout_ref.model.action_chunks_len=$action_chunks_len \
    actor_rollout_ref.model.flow_num_steps=$flow_num_steps \
    actor_rollout_ref.model.flow_eval_num_steps=$flow_num_steps \
    actor_rollout_ref.model.flow_noise_level=$flow_noise_level \
    actor_rollout_ref.model.flow_sde_steps=$flow_sde_steps \
    actor_rollout_ref.actor.optim.lr=$LR \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=$WARMUP_RATIO \
    actor_rollout_ref.actor.optim.weight_decay=$WEIGHT_DECAY \
    actor_rollout_ref.actor.optim.betas="[0.9,$ADAM_BETA2]" \
    actor_rollout_ref.actor.optim.adam_dtype=$ADAM_DTYPE \
    actor_rollout_ref.actor.optim.warmup_style=constant \
    actor_rollout_ref.actor.optim.value_head_lr=$VALUE_HEAD_LR \
    actor_rollout_ref.actor.ppo_mini_batch_size=$((train_batch_size * n_samples / 4)) \
    actor_rollout_ref.actor.ppo_micro_batch_size=$NUM_GPUS \
    actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.grad_offload=$GRAD_OFFLOAD \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$OPTIMIZER_OFFLOAD \
    actor_rollout_ref.actor.accumulation_no_sync=$FSDP_ACCUMULATION_NO_SYNC \
    actor_rollout_ref.actor.grad_clip=$GRAD_CLIP \
    actor_rollout_ref.actor.clip_ratio_high=$clip_ratio_high \
    actor_rollout_ref.actor.clip_ratio_low=$clip_ratio_low \
    actor_rollout_ref.actor.num_images_in_input=1 \
    actor_rollout_ref.actor.traj_mini_batch_size=$traj_mini_batch_size \
    actor_rollout_ref.actor.action_token_len=$action_token_len \
    actor_rollout_ref.actor.action_chunks_len=$action_chunks_len \
    actor_rollout_ref.actor.value_choice=$value_choice \
    actor_rollout_ref.actor.attn_mode=$attn_mode \
    actor_rollout_ref.actor.entropy_coeff=0. \
    actor_rollout_ref.actor.input_mode=$input_mode \
    actor_rollout_ref.model.enable_gradient_checkpointing=False \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.rollout.twin2_task_config=demo_randomized \
    actor_rollout_ref.rollout.twin2_ckpt_setting=demo_randomized \
    actor_rollout_ref.rollout.twin2_instruction_type=seen \
    actor_rollout_ref.rollout.num_images_in_input=1 \
    actor_rollout_ref.rollout.use_proprio=False \
    actor_rollout_ref.rollout.val_micro_batch_size=$val_micro_batch_size \
    actor_rollout_ref.rollout.image_size=$image_size \
    actor_rollout_ref.rollout.temperature=$RL_TEMPERATURE \
    actor_rollout_ref.rollout.do_sample=True \
    actor_rollout_ref.rollout.experiment_name=$EXPERIMENT_NAME \
    actor_rollout_ref.rollout.micro_batch_size=$micro_batch_size \
    actor_rollout_ref.rollout.unnorm_key=robotwin \
    actor_rollout_ref.rollout.model_name=$MODEL_NAME \
    actor_rollout_ref.rollout.model_family=$VLA_NAME \
    actor_rollout_ref.rollout.task_suite_name=$DATASET_NAME \
    actor_rollout_ref.rollout.pretrained_checkpoint="$STUDENT_MODEL_PATH" \
    actor_rollout_ref.rollout.center_crop=$center_crop \
    actor_rollout_ref.rollout.action_token_len=$action_token_len \
    actor_rollout_ref.rollout.action_chunks_len=$action_chunks_len \
    actor_rollout_ref.rollout.max_prompt_length=$max_prompt_length \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=hf \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.9 \
    actor_rollout_ref.rollout.data_status="$DATA_STATUS" \
    actor_rollout_ref.rollout.value_choice=$value_choice \
    actor_rollout_ref.rollout.bootstrap=$bootstrap \
    actor_rollout_ref.rollout.attn_mode=$attn_mode \
    actor_rollout_ref.rollout.input_mode=$input_mode \
    actor_rollout_ref.rollout.save_rollout_video=$SAVE_ROLLOUT_VIDEO \
    teacher.micro_batch_size=$NUM_GPUS \
    teacher.model.path="$TEACHER_MODEL_PATH" \
    teacher.model.model_name=$MODEL_NAME \
    teacher.model.vla=$VLA_NAME \
    teacher.model.fsdp_config.param_offload=True \
    reopd.strategy.total_steps=$FUSION_EPOCHS \
    reopd.strategy.opd_start=$FUSION_START \
    reopd.strategy.opd_end=$FUSION_END \
    reopd.teacher_value=$TEACHER_VALUE \
    reopd.use_task_rewards=$USE_TASK_REWARDS \
    reopd.value_loss_weight=$VALUE_LOSS_WEIGHT \
    reopd.opd_temperature=$OPD_TEMPERATURE \
    reopd.teacher_temperature=$TEACHER_TEMPERATURE \
    trainer.logger=['console','wandb'] \
    trainer.wandb_mode="${WANDB_MODE:-online}" \
    trainer.runtime_env="$ALIGN_PATH" \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.default_local_dir="$MODEL_SAVE_DIR" \
    trainer.n_gpus_per_node=$NUM_GPUS \
    trainer.nnodes=$NUM_NODES \
    trainer.test_freq=$TEST_FREQ \
    trainer.save_freq=$SAVE_FREQ \
    trainer.max_ckpts=$MAX_CKPTS \
    trainer.total_epochs=$TOTAL_EPOCHS \
    trainer.val_only=$VAL_ONLY \
    trainer.val_before_train=$VAL_BEFORE_TRAIN \
    trainer.lr_half_step=$LR_HALF_STEP \
    algorithm.kl_ctrl.kl_coef=0.00 \
    algorithm.adv_estimator=gae \
    algorithm.lam=$GAE_LAMBDA \
    algorithm.gamma=$GAE_GAMMA \
    algorithm.adv_params.verifier_gamma=1.0 \
    algorithm.adv_params.reward_model_gamma=1.0
