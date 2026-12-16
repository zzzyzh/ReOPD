#!/bin/bash

# Qwen Flow LIBERO ReOPD training script for verl.trainer.main_reopd.
#
# Usage:
#   bash ppu/libero/flow_reopd.sh STUDENT_MODEL TEACHER_MODEL DATASET_NAME \
#        STUDENT_MODEL_PATH TEACHER_MODEL_PATH
#
# Positional args (all required):
#   $1  STUDENT_MODEL          : qwen3vl-4b | qwen3vl-4b_1b
#   $2  TEACHER_MODEL          : qwen3vl-4b
#   $3  DATASET_NAME           : libero_spatial | libero_object | libero_goal | libero_10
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
# Required environment: PPU_VENV (PPU Python venv) and PPU_LIBERO_ROOT (LIBERO checkout).
#
# Experiment name:
#   <TEACHER_MODEL>_<STUDENT_MODEL>_reopd_<DATASET_NAME>_...
#
# Example:
#   bash ppu/libero/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b libero_spatial /path/student/tfmr /path/teacher

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
: "${PPU_VENV:?set PPU_VENV to the PPU Python venv}"
: "${PPU_LIBERO_ROOT:?set PPU_LIBERO_ROOT to the LIBERO checkout}"
PPU_PYTHON="${PPU_PYTHON:-${PPU_VENV}/bin/python}"
PPU_RUNTIME_ROOT="${PPU_RUNTIME_ROOT:-/tmp/reopd-ppu-runtime}"

export PATH="${PPU_VENV}/bin:${PATH}"
export TRAIN_SEED=0
export PYTHONHASHSEED="$TRAIN_SEED"
export PYTHONPATH="${REPO_ROOT}:${PPU_LIBERO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PPU_RUNTIME_ROOT}/cache}"
export HF_HOME="${HF_HOME:-${PPU_RUNTIME_ROOT}/huggingface}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${PPU_RUNTIME_ROOT}/matplotlib}"
export TMPDIR="${TMPDIR:-${PPU_RUNTIME_ROOT}/tmp}"
export RAY_TMPDIR="${RAY_TMPDIR:-${PPU_RUNTIME_ROOT}/ray}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${REPO_ROOT}/.libero}"
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$MPLCONFIGDIR" "$TMPDIR" "$RAY_TMPDIR"

# Compatibility for LIBERO's NumPy-based init-state files under PyTorch >= 2.6.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"

# PPU compute is CUDA-compatible, while LIBERO renders through Mesa EGL.
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-${LIBERO_MUJOCO_EGL_DEVICE_ID:-0}}"
export LIBERO_MUJOCO_EGL_DEVICE_ID="${LIBERO_MUJOCO_EGL_DEVICE_ID:-0}"
export LIBERO_MP_START_METHOD="${LIBERO_MP_START_METHOD:-spawn}"
export LIBERO_PPU_RENDER=1
if [ "${USE_NVIDIA_EGL_VENDOR:-0}" = "1" ]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-${REPO_ROOT}/setup/nvidia_egl_vendor.json}"
else
    unset __EGL_VENDOR_LIBRARY_FILENAMES
fi

export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_MIN_NCHANNELS="${NCCL_MIN_NCHANNELS:-16}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-PHB}"
export WANDB_BASE_URL=https://api.bandw.top
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"
export RAY_ENABLE_UV_RUN_RUNTIME_ENV="${RAY_ENABLE_UV_RUN_RUNTIME_ENV:-0}"
export RAY_OVERRIDE_NUM_GPUS="${RAY_OVERRIDE_NUM_GPUS:-8}"
export RAY_INCLUDE_DASHBOARD="${RAY_INCLUDE_DASHBOARD:-0}"
# export CUDA_LAUNCH_BLOCKING=1
# export TORCH_USE_CUDA_DSA=1

export ROBOT_PLATFORM=LIBERO
export HYDRA_FULL_ERROR=1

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
ALIGN_PATH="${REPO_ROOT}/ppu/runtime_env.json"

MODEL_NAME="qwen3_vl"
VLA_NAME="qwen-flow"
LR=2e-5
VALUE_HEAD_LR=2e-4

WEIGHT_DECAY=0
GRAD_CLIP=10
WARMUP_RATIO=0.02
ADAM_BETA2=0.95
ADAM_DTYPE=bf16
center_crop=True
max_prompt_length=95
image_size=256

# Five SDE denoising steps on every task; ODE evaluation reuses that count.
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
PROJECT_NAME="ReOPD-LIBERO"

libero_spatial_max_steps=240
libero_object_max_steps=320
libero_goal_max_steps=320
libero_10_max_steps=576

val_micro_batch_size=16
val_batch_size=496
train_batch_size=512
n_samples=1
micro_batch_size=16
case "$DATASET_NAME" in
    libero_spatial)
        traj_mini_batch_size=15
        ;;
    libero_object|libero_goal)
        traj_mini_batch_size=20
        ;;
    libero_10)
        traj_mini_batch_size=18
        ;;
esac

clip_ratio_high=0.28
clip_ratio_low=0.2
accuracy_lower_bound=0
accuracy_upper_bound=1

TEST_FREQ=5
SAVE_FREQ=10
MAX_CKPTS=5
TOTAL_EPOCHS=500
case "$DATASET_NAME" in
    libero_spatial|libero_object|libero_goal)
        FUSION_EPOCHS=250
        ;;
    libero_10)
        FUSION_EPOCHS=400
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

"$PPU_PYTHON" -u -m verl.trainer.main_reopd \
    policy=flow \
    hydra.run.dir=$OUTPUTS_DIR \
    verifier.reward_coef=$REWARD_COEF \
    data.task_suite_name=$DATASET_NAME \
    data.num_trials_per_task=50 \
    data.n_samples=$n_samples \
    data.filter_accuracy=True \
    data.accuracy_lower_bound=$accuracy_lower_bound \
    data.accuracy_upper_bound=$accuracy_upper_bound \
    data.oversample_factor=1 \
    data.train_batch_size=$train_batch_size \
    data.val_batch_size=$val_batch_size \
    actor_rollout_ref.model.path=$STUDENT_MODEL_PATH \
    actor_rollout_ref.model.vla=$VLA_NAME \
    actor_rollout_ref.model.model_name=$MODEL_NAME \
    actor_rollout_ref.model.action_mode=flow \
    actor_rollout_ref.model.input_model=$STUDENT_MODEL \
    actor_rollout_ref.model.action_token_len=7 \
    actor_rollout_ref.model.action_chunks_len=8 \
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
    actor_rollout_ref.actor.action_token_len=7 \
    actor_rollout_ref.actor.action_chunks_len=8 \
    actor_rollout_ref.actor.value_choice=$value_choice \
    actor_rollout_ref.actor.attn_mode=$attn_mode \
    actor_rollout_ref.actor.entropy_coeff=0. \
    actor_rollout_ref.actor.input_mode=$input_mode \
    actor_rollout_ref.model.enable_gradient_checkpointing=False \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.rollout.num_images_in_input=1 \
    actor_rollout_ref.rollout.use_proprio=False \
    actor_rollout_ref.rollout.val_micro_batch_size=$val_micro_batch_size \
    actor_rollout_ref.rollout.image_size=$image_size \
    actor_rollout_ref.rollout.temperature=$RL_TEMPERATURE \
    actor_rollout_ref.rollout.do_sample=True \
    actor_rollout_ref.rollout.experiment_name=$EXPERIMENT_NAME \
    actor_rollout_ref.rollout.micro_batch_size=$micro_batch_size \
    actor_rollout_ref.rollout.unnorm_key=$DATASET_NAME \
    actor_rollout_ref.rollout.model_name=$MODEL_NAME \
    actor_rollout_ref.rollout.model_family=$VLA_NAME \
    actor_rollout_ref.rollout.task_suite_name=$DATASET_NAME \
    actor_rollout_ref.rollout.libero_spatial_max_steps=$libero_spatial_max_steps \
    actor_rollout_ref.rollout.libero_object_max_steps=$libero_object_max_steps \
    actor_rollout_ref.rollout.libero_goal_max_steps=$libero_goal_max_steps \
    actor_rollout_ref.rollout.libero_10_max_steps=$libero_10_max_steps \
    actor_rollout_ref.rollout.num_steps_wait=10 \
    actor_rollout_ref.rollout.pretrained_checkpoint=$STUDENT_MODEL_PATH \
    actor_rollout_ref.rollout.center_crop=$center_crop \
    actor_rollout_ref.rollout.action_token_len=7 \
    actor_rollout_ref.rollout.action_chunks_len=8 \
    actor_rollout_ref.rollout.max_prompt_length=$max_prompt_length \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=hf \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.9 \
    actor_rollout_ref.rollout.data_status=$DATA_STATUS \
    actor_rollout_ref.rollout.value_choice=$value_choice \
    actor_rollout_ref.rollout.bootstrap=$bootstrap \
    actor_rollout_ref.rollout.attn_mode=$attn_mode \
    actor_rollout_ref.rollout.input_mode=$input_mode \
    actor_rollout_ref.rollout.save_rollout_video=$SAVE_ROLLOUT_VIDEO \
    teacher.micro_batch_size=$NUM_GPUS \
    teacher.model.path=$TEACHER_MODEL_PATH \
    +teacher.data_status=${TEACHER_MODEL_PATH}/statistics.json \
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
    trainer.wandb_mode=online \
    trainer.runtime_env=$ALIGN_PATH \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.default_local_dir=$MODEL_SAVE_DIR \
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
