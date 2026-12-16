"""Dedicated entrypoint for LIBERO/RoboTwin action-only ReOPD (OFT or Flow heads)."""

import math

import hydra
import ray
from omegaconf import OmegaConf

from verl.trainer.ppo.ray_trainer import build_seeded_runtime_env, seed_everything
from verl.trainer.reopd.core_algos import FusionWeightStrategy


def validate_reopd_config(config):
    """Reject unsupported ReOPD configurations before Ray/GPU startup."""

    errors = []
    policy = config.actor_rollout_ref
    if policy.actor.optim.get('adam_dtype', 'fp32') not in ('bf16', 'fp32'):
        errors.append('actor_rollout_ref.actor.optim.adam_dtype must be bf16 or fp32')
    is_flow = policy.model.action_mode == "flow"
    world_size = int(config.trainer.n_gpus_per_node) * int(config.trainer.nnodes)
    if world_size <= 0:
        errors.append("trainer world size must be positive")
    if policy.actor.strategy != "fsdp":
        errors.append("ReOPD only supports actor.strategy=fsdp")
    if policy.model.action_mode not in ("oft", "flow"):
        errors.append("ReOPD supports action_mode=oft or flow")
    family = "qwen-flow" if is_flow else "qwen-oft"
    if policy.model.vla != family or config.teacher.model.vla != family:
        errors.append(f"ReOPD student and teacher must both use {family}")
    if is_flow:
        # Student sampling, snapshot and teacher scoring share one transition kernel, so
        # their runtime settings must match; rollout.temperature does not act on Flow actions.
        from verl.utils.vla_utils.flow_matching import FlowRuntimeConfig

        try:
            runtime = FlowRuntimeConfig.from_config(policy.model)
            for section in (policy.actor, policy.rollout):
                if FlowRuntimeConfig.from_config(section) != runtime:
                    errors.append("Flow model/actor/rollout runtime settings must match")
        except ValueError as exc:
            errors.append(str(exc))
        if float(config.reopd.teacher_temperature) != 1.0:
            errors.append("Flow teacher_temperature must be 1; transition noise defines its covariance")
        if int(policy.model.get("lora_rank", 0)) > 0:
            errors.append("Flow ReOPD currently requires full-parameter training")
        if config.reopd.get("teacher_value", False) is True:
            errors.append("reopd.teacher_value is implemented for OFT teachers only; set it to False")
    task_suite_name = str(config.data.task_suite_name).lower()
    is_robotwin = task_suite_name.startswith("robotwin2_")
    if not (task_suite_name.startswith("libero") or is_robotwin):
        errors.append("ReOPD only supports LIBERO or RoboTwin 2.0 task suites")
    if policy.rollout.name != "hf":
        errors.append("ReOPD requires rollout.name=hf")
    if policy.rollout.get("use_proprio", False):
        errors.append("ReOPD v1 does not support proprio inputs")
    if policy.actor.use_dynamic_bsz:
        errors.append("ReOPD requires actor.use_dynamic_bsz=False")
    if config.algorithm.adv_estimator != "gae":
        errors.append("ReOPD v1 requires algorithm.adv_estimator=gae")
    if float(config.algorithm.kl_ctrl.kl_coef) != 0.0:
        errors.append("ReOPD requires algorithm.kl_ctrl.kl_coef=0")
    if config.reward_model.enable:
        errors.append("ReOPD does not use a separate reward model")
    if float(config.verifier.reward_coef) != 5.0:
        errors.append("ReOPD v1 uses verifier.reward_coef=5")
    if int(config.trainer.critic_warmup) != 0:
        errors.append("ReOPD requires trainer.critic_warmup=0")
    if int(policy.actor.ppo_epochs) != 1:
        errors.append("ReOPD v1 requires actor.ppo_epochs=1")
    optim = policy.actor.optim
    for warmup_name in (
        "lr_warmup_steps_ratio",
        "actor_lr_warmup_steps_ratio",
        "value_head_lr_warmup_steps_ratio",
    ):
        warmup_ratio = float(optim.get(warmup_name, 0.0))
        if not math.isfinite(warmup_ratio) or not 0.0 <= warmup_ratio <= 1.0:
            errors.append(f"actor.optim.{warmup_name} must be finite and within [0, 1]")

    for section_name, section in (("actor", policy.actor), ("rollout", policy.rollout)):
        if section.vla != policy.model.vla:
            errors.append(f"{section_name}.vla must match model.vla")
        if section.action_mode != policy.model.action_mode:
            errors.append(f"{section_name}.action_mode must match model.action_mode")

    action_chunks_len = int(policy.model.action_chunks_len)
    action_token_len = int(policy.model.action_token_len)
    expected_chunks, expected_tokens = (25, 14) if is_robotwin else (8, 7)
    if (action_chunks_len, action_token_len) != (expected_chunks, expected_tokens):
        errors.append(
            f"ReOPD requires {expected_chunks} action chunks x {expected_tokens} "
            f"action tokens for {config.data.task_suite_name}"
        )
    for section_name, section in (("actor", policy.actor), ("rollout", policy.rollout)):
        if (
            int(section.action_chunks_len) != action_chunks_len
            or int(section.action_token_len) != action_token_len
        ):
            errors.append(f"{section_name} action chunk/token lengths must match the model")

    for field_name in ("attn_mode", "value_choice", "input_mode"):
        if policy.actor.get(field_name) != policy.rollout.get(field_name):
            errors.append(f"actor and rollout {field_name} settings must match")

    actor_micro_batch_size = int(policy.actor.ppo_micro_batch_size)
    actor_mini_batch_size = int(policy.actor.ppo_mini_batch_size)
    teacher_micro_batch_size = int(config.teacher.micro_batch_size)
    if actor_micro_batch_size <= 0:
        errors.append("actor.ppo_micro_batch_size must be positive")
    if actor_mini_batch_size <= 0:
        errors.append("actor.ppo_mini_batch_size must be positive")
    if teacher_micro_batch_size <= 0:
        errors.append("teacher.micro_batch_size must be positive")
    if world_size > 0:
        if actor_micro_batch_size != world_size:
            errors.append(
                "actor.ppo_micro_batch_size must equal trainer world size so each "
                "ReOPD rank receives one trajectory"
            )
        if teacher_micro_batch_size % world_size != 0:
            errors.append("teacher.micro_batch_size must be divisible by world size")
    if actor_micro_batch_size > 0 and actor_mini_batch_size % actor_micro_batch_size != 0:
        errors.append("actor PPO mini batch must be divisible by micro batch")

    suite_max_steps_key = f"{config.data.task_suite_name}_max_steps"
    suite_max_steps = policy.rollout.get(suite_max_steps_key, None)
    if suite_max_steps is not None and action_chunks_len > 0:
        max_steps = int(suite_max_steps)
        trajectory_chunk = int(policy.actor.traj_mini_batch_size)
        if max_steps % action_chunks_len != 0:
            errors.append(f"{suite_max_steps_key} must be divisible by action_chunks_len")
        elif trajectory_chunk <= 0 or (max_steps // action_chunks_len) % trajectory_chunk != 0:
            errors.append(
                "rollout trajectory length must be divisible by actor.traj_mini_batch_size"
            )

    reopd = config.reopd
    if int(reopd.top_k) != 0:
        errors.append("ReOPD fuses the teacher credit of the sampled actions; reopd.top_k must be 0")

    if not bool(reopd.use_task_rewards):
        errors.append("ReOPD requires reopd.use_task_rewards=True")
    opd_temperature = float(reopd.get("opd_temperature", 0.0))
    if not math.isfinite(opd_temperature) or opd_temperature <= 0.0:
        errors.append("reopd.opd_temperature must be finite and positive")
    elif float(reopd.teacher_temperature) != opd_temperature:
        errors.append(
            "reopd.teacher_temperature must equal reopd.opd_temperature so the "
            "OPD branch compares student and teacher at one temperature"
        )
    rl_temperature = float(policy.rollout.temperature)
    if not math.isfinite(rl_temperature) or rl_temperature <= 0.0:
        errors.append("RL rollout temperature must be finite and positive")

    if rl_temperature != opd_temperature:
        errors.append("advantage fusion requires equal rollout and OPD temperatures")
    teacher_value = reopd.get("teacher_value", False)
    if not isinstance(teacher_value, bool):
        errors.append("reopd.teacher_value must be a boolean")

    value_loss_weight = float(reopd.value_loss_weight)
    if not math.isfinite(value_loss_weight) or value_loss_weight < 0.0:
        errors.append("reopd.value_loss_weight must be finite and non-negative")

    try:
        FusionWeightStrategy.from_config(reopd, config.trainer.total_epochs)
    except (ValueError, TypeError) as exc:
        errors.append(f"invalid reopd.strategy settings: {exc}")
    if not policy.model.path:
        errors.append("student checkpoint path is required")
    if not config.teacher.model.path:
        errors.append("teacher checkpoint path is required")
    if errors:
        raise ValueError("Invalid ReOPD configuration:\n- " + "\n- ".join(errors))


@hydra.main(config_path="config", config_name="reopd_trainer", version_base=None)
def main(config):
    validate_reopd_config(config)
    seed = int(config.trainer.get('seed', 0))
    seed_everything(seed)
    if not ray.is_initialized():
        ray.init(runtime_env=build_seeded_runtime_env(config.trainer.runtime_env, seed))
    ray.get(main_task.remote(config))


@ray.remote
def main_task(config):
    seed_everything(int(config.trainer.get('seed', 0)))
    from omegaconf import OmegaConf

    from verl.single_controller.ray import RayWorkerGroup
    from verl.trainer.ppo.ray_trainer import ResourcePoolManager
    from verl.trainer.robot_reward import RLRewardManager
    from verl.trainer.roles import Role
    from verl.trainer.reopd.ray_trainer import ReOPDTrainer
    from verl.utils import hf_tokenizer
    from verl.utils.fs import copy_local_path_from_hdfs
    from verl.workers.reopd.fsdp_workers import (
        FlowReOPDActorRolloutWorker,
        RobReOPDActorRolloutWorker,
        RobReOPDTeacherWorker,
    )

    OmegaConf.resolve(config)
    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)
    tokenizer = hf_tokenizer(local_path)

    global_pool_id = "global_pool"
    is_flow = config.actor_rollout_ref.model.action_mode == "flow"
    role_worker_mapping = {
        Role.ActorRollout: ray.remote(
            FlowReOPDActorRolloutWorker if is_flow else RobReOPDActorRolloutWorker
        ),
        Role.Teacher: ray.remote(RobReOPDTeacherWorker),
    }
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.Teacher: global_pool_id,
    }
    resource_pool_manager = ResourcePoolManager(
        resource_pool_spec=resource_pool_spec,
        mapping=mapping,
    )
    reward_fn = RLRewardManager(num_examine=0, config=config)
    val_reward_fn = RLRewardManager(num_examine=1, config=config)
    trainer = ReOPDTrainer(
        config=config,
        tokenizer=tokenizer,
        role_worker_mapping=role_worker_mapping,
        resource_pool_manager=resource_pool_manager,
        ray_worker_group_cls=RayWorkerGroup,
        reward_fn=reward_fn,
        val_reward_fn=val_reward_fn,
    )
    trainer.init_workers()
    trainer.fit()


if __name__ == "__main__":
    main()
