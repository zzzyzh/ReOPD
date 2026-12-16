#!/bin/bash

# Qwen Flow RoboTwin 2.0 RL training script for verl.trainer.main_ppo.
#
# Usage:
#   bash scripts/robotwin/flow_rl.sh INPUT_MODEL DATASET_NAME SFT_MODEL_PATH
#
# Positional args (all required):
#   $1  INPUT_MODEL      : qwen3vl-4b | qwen3vl-4b_1b
#   $2  DATASET_NAME     : robotwin2_<task>
#   $3  SFT_MODEL_PATH   : path to SFT checkpoint, usually ending with /tfmr
#
# A training checkpoint (training_config.yaml or trainer_state.pt) given as SFT_MODEL_PATH is
# resumed instead of starting a fresh run, unless VAL_ONLY=True below (evaluation only;
# the experiment name then gets _eval_<checkpoint dir name>).
#
# Experiment name:
#   <INPUT_MODEL>_rl_<DATASET_NAME>_...
#
# Examples:
#   bash scripts/robotwin/flow_rl.sh qwen3vl-4b robotwin2_lift_pot /path/to/action/checkpoint/tfmr

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ROBOTWIN_ROOT="${REPO_ROOT}/verl/utils/envs/robotwin2"
export PYTHONPATH="${ROBOTWIN_ROOT}:${ROBOTWIN_ROOT}/description/utils:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export TRAIN_SEED=0
export PYTHONHASHSEED="$TRAIN_SEED"

# The container provides NVIDIA's EGL library but not its GLVND vendor manifest.
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-${REPO_ROOT}/setup/nvidia_egl_vendor.json}"

export NCCL_DEBUG=WARN
export NCCL_MIN_NCHANNELS=16
export NCCL_P2P_LEVEL=PHB
export WANDB_BASE_URL=https://api.bandw.top
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=true
# export CUDA_LAUNCH_BLOCKING=1
# export TORCH_USE_CUDA_DSA=1

export ROBOT_PLATFORM=ALOHA
export ROBOTWIN_ENV_BACKEND="${ROBOTWIN_ENV_BACKEND:-process}"
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-${REPO_ROOT}/setup/nvidia_vulkan_icd.json}"
export ROBOTWIN_TRAIN_SEEDS_FILE="${ROBOTWIN_TRAIN_SEEDS_FILE:-${ROBOTWIN_ROOT}/seeds/robotwin2_train_seeds.json}"
export ROBOTWIN_EVAL_SEEDS_FILE="${ROBOTWIN_EVAL_SEEDS_FILE:-${ROBOTWIN_ROOT}/seeds/robotwin2_eval_seeds.json}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export USE_TF=0 USE_FLAX=0 PYTHONDONTWRITEBYTECODE=1
export RAY_USAGE_STATS_ENABLED=0 RAY_memory_monitor_refresh_ms=0
export HYDRA_FULL_ERROR=1

INPUT_MODEL=$1
DATASET_NAME=$2
SFT_MODEL_PATH=$3

VAL_BEFORE_TRAIN=True
VAL_ONLY=False
SAVE_ROLLOUT_VIDEO=False

source "${REPO_ROOT}/scripts/run_resume_train.sh"
# VAL_ONLY=True evaluates the given checkpoint and never resumes it.
if [ "$VAL_ONLY" != "True" ]; then
    run_resume_train "$SFT_MODEL_PATH"
fi

GRAD_OFFLOAD=True
OPTIMIZER_OFFLOAD=True
FSDP_ACCUMULATION_NO_SYNC=True

BASE_DIR="${RL_BASE_DIR:-${REPO_ROOT}/outputs/exps}"

NUM_GPUS=8
NUM_NODES=1
ALIGN_PATH="${REPO_ROOT}/scripts/runtime_env.json"

MODEL_NAME="qwen3_vl"
VLA_NAME="qwen-flow"
TEMPERATURE=1.0

case "$INPUT_MODEL" in
    qwen3vl-4b)
        LR=2e-5
        VALUE_HEAD_LR=2e-4
        ;;
    qwen3vl-4b_1b)
        LR=1e-5
        VALUE_HEAD_LR=1e-4
        ;;
esac

WEIGHT_DECAY=0
REWARD_COEF=5
GRAD_CLIP=10
WARMUP_RATIO=0.01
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
# Executed SDE steps per decision (1 or 2); each one is a PPO action.
flow_sde_steps=1

bootstrap='none'
input_mode='ids'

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
LR_HALF_STEP=-1

if [ "$(basename "$SFT_MODEL_PATH")" = "tfmr" ]; then
    DATA_STATUS="$(dirname "$SFT_MODEL_PATH")/stats_data.json"
elif [ -f "${SFT_MODEL_PATH}/statistics.json" ]; then
    DATA_STATUS="${SFT_MODEL_PATH}/statistics.json"
else
    DATA_STATUS="${SFT_MODEL_PATH}/stats_data.json"
fi

EVAL_TAG=""
if [ "$VAL_ONLY" = "True" ]; then
    EVAL_TAG="_eval_$(basename "$SFT_MODEL_PATH")"
fi

EXPERIMENT_NAME="${INPUT_MODEL}_rl_${DATASET_NAME}_s${flow_num_steps}_sde${flow_sde_steps}_eta${flow_noise_level}_epochs${TOTAL_EPOCHS}_warmup${WARMUP_RATIO}_adam_${ADAM_BETA2//./_}_${ADAM_DTYPE}_lr${LR}_${VALUE_HEAD_LR}_clip${clip_ratio_high}_${clip_ratio_low}${EVAL_TAG}_1107"

# The run directory mirrors W&B: project / group / experiment.
EXPERIMENT_DIR="${BASE_DIR}/${PROJECT_NAME}/${DATASET_NAME}_rl/${EXPERIMENT_NAME}"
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

python -u -m verl.trainer.main_ppo \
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
    actor_rollout_ref.model.path="$SFT_MODEL_PATH" \
    actor_rollout_ref.model.action_mode=flow \
    actor_rollout_ref.model.vla=$VLA_NAME \
    actor_rollout_ref.model.model_name=$MODEL_NAME \
    actor_rollout_ref.model.input_model=$INPUT_MODEL \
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
    actor_rollout_ref.rollout.temperature=$TEMPERATURE \
    actor_rollout_ref.rollout.do_sample=True \
    actor_rollout_ref.rollout.experiment_name=$EXPERIMENT_NAME \
    actor_rollout_ref.rollout.micro_batch_size=$micro_batch_size \
    actor_rollout_ref.rollout.unnorm_key=robotwin \
    actor_rollout_ref.rollout.model_name=$MODEL_NAME \
    actor_rollout_ref.rollout.model_family=$VLA_NAME \
    actor_rollout_ref.rollout.task_suite_name=$DATASET_NAME \
    actor_rollout_ref.rollout.pretrained_checkpoint="$SFT_MODEL_PATH" \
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
    actor_rollout_ref.ref.log_prob_micro_batch_size=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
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
    algorithm.lam=0.95 \
    algorithm.gamma=0.99 \
    algorithm.adv_params.verifier_gamma=1.0 \
    algorithm.adv_params.reward_model_gamma=1.0
