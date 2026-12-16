"""Dedicated entrypoint for LIBERO on-policy distillation."""

import json
import os

import hydra
import ray

from verl.trainer.opd import core_algos
from verl.trainer.opd.reward import OPDRewardManager
from verl.trainer.ppo.ray_trainer import (
    build_seeded_runtime_env,
    seed_everything,
)


def validate_opd_config(config):
    """Reject unsupported or contradictory OPD configurations before Ray/GPU startup."""
    errors = []
    policy = config.actor_rollout_ref
    if policy.actor.optim.get('adam_dtype', 'fp32') not in ('bf16', 'fp32'):
        errors.append('actor_rollout_ref.actor.optim.adam_dtype must be bf16 or fp32')
    is_flow = policy.model.action_mode == 'flow'
    world_size = int(config.trainer.n_gpus_per_node) * int(config.trainer.nnodes)
    if world_size <= 0:
        errors.append('trainer world size must be positive')
    if policy.actor.strategy != 'fsdp':
        errors.append('OPD only supports actor.strategy=fsdp')
    if policy.model.action_mode not in ('oft', 'flow'):
        errors.append('OPD supports action_mode=oft or flow')
    for section_name, section in (
        ('actor', policy.actor),
        ('rollout', policy.rollout),
    ):
        if section.vla != policy.model.vla:
            errors.append(f'{section_name}.vla must match model.vla')
        if section.action_mode != policy.model.action_mode:
            errors.append(f'{section_name}.action_mode must match model.action_mode')
    family = 'qwen-flow' if is_flow else 'qwen-oft'
    if policy.model.vla != family or config.teacher.model.vla != family:
        errors.append(f'OPD student and teacher must both use {family}')
    if is_flow:
        from verl.utils.vla_utils.flow_matching import FlowRuntimeConfig

        try:
            runtime = FlowRuntimeConfig.from_config(policy.model)
            for section in (policy.actor, policy.rollout):
                if FlowRuntimeConfig.from_config(section) != runtime:
                    errors.append('Flow model/actor/rollout runtime settings must match')
        except ValueError as exc:
            errors.append(str(exc))
        if int(config.opd.top_k) != 0:
            errors.append('Flow OPD requires opd.top_k=0; Gaussian policies have no categorical support')
        if float(config.opd.teacher_temperature) != 1.0:
            errors.append('Flow teacher_temperature must be 1; transition noise defines its covariance')
        if int(policy.model.get('lora_rank', 0)) > 0:
            errors.append('Flow OPD currently requires full-parameter training')
    task_suite_name = str(config.data.task_suite_name)
    if not (
        task_suite_name.startswith('libero')
        or task_suite_name.startswith('robotwin2_')
    ):
        errors.append('OPD only supports LIBERO or RoboTwin 2.0 task suites')
    if policy.rollout.name != 'hf':
        errors.append('OPD requires rollout.name=hf')
    if policy.rollout.get('use_proprio', False):
        errors.append('OPD teacher preprocessing does not support proprio inputs')
    if policy.actor.use_dynamic_bsz:
        errors.append('OPD requires actor.use_dynamic_bsz=False')

    actor_micro_batch_size = int(policy.actor.ppo_micro_batch_size)
    actor_mini_batch_size = int(policy.actor.ppo_mini_batch_size)
    teacher_micro_batch_size = int(config.teacher.micro_batch_size)
    if actor_micro_batch_size <= 0:
        errors.append('actor.ppo_micro_batch_size must be positive')
    if actor_mini_batch_size <= 0:
        errors.append('actor.ppo_mini_batch_size must be positive')
    if teacher_micro_batch_size <= 0:
        errors.append('teacher.micro_batch_size must be positive')
    if world_size > 0:
        if actor_micro_batch_size != world_size:
            errors.append(
                'actor.ppo_micro_batch_size must equal the trainer world size '
                'so each OPD rank receives one trajectory'
            )
        if teacher_micro_batch_size % world_size != 0:
            errors.append('teacher.micro_batch_size must be divisible by world size')
    if (
        actor_micro_batch_size > 0
        and actor_mini_batch_size % actor_micro_batch_size != 0
    ):
        errors.append('actor PPO mini batch must be divisible by micro batch')

    action_chunks_len = int(policy.model.action_chunks_len)
    action_token_len = int(policy.model.action_token_len)
    if action_chunks_len <= 0 or action_token_len <= 0:
        errors.append('action chunk/token lengths must be positive')
    for section_name, section in (
        ('actor', policy.actor),
        ('rollout', policy.rollout),
    ):
        if (
            int(section.action_chunks_len) != action_chunks_len
            or int(section.action_token_len) != action_token_len
        ):
            errors.append(
                f'{section_name} action chunk/token lengths must match the model'
            )
    for field_name in ('attn_mode', 'value_choice', 'input_mode'):
        if policy.actor.get(field_name) != policy.rollout.get(field_name):
            errors.append(f'actor and rollout {field_name} settings must match')

    suite_max_steps_key = f'{config.data.task_suite_name}_max_steps'
    suite_max_steps = policy.rollout.get(suite_max_steps_key, None)
    if suite_max_steps is not None and action_chunks_len > 0:
        max_steps = int(suite_max_steps)
        trajectory_chunk = int(policy.actor.traj_mini_batch_size)
        if max_steps % action_chunks_len != 0:
            errors.append(f'{suite_max_steps_key} must be divisible by action_chunks_len')
        elif trajectory_chunk <= 0 or (max_steps // action_chunks_len) % trajectory_chunk != 0:
            errors.append(
                'rollout trajectory length must be divisible by actor.traj_mini_batch_size'
            )

    top_k = int(config.opd.top_k)
    if top_k < 0 or top_k > 256:
        errors.append(
            'opd.top_k must be between 0 and the 256-token action vocabulary size'
        )
    elif top_k == 0:
        # Sampled OPD scores the executed bins directly. Candidate-support
        # knobs are inert, and task rewards belong to ReOPD.
        if config.opd.use_task_rewards:
            errors.append(
                'opd.top_k=0 selects a sampled objective, which does not support '
                'opd.use_task_rewards'
            )
    else:
        if config.opd.top_k_strategy not in (
            'only_stu', 'only_tch', 'intersection', 'union'
        ):
            errors.append('unsupported opd.top_k_strategy')
        if config.opd.reward_weight_mode not in core_algos.OPD_REWARD_WEIGHT_MODES:
            errors.append(
                'opd.reward_weight_mode must be one of '
                f'{core_algos.OPD_REWARD_WEIGHT_MODES}'
            )
    if float(config.opd.teacher_temperature) <= 0:
        errors.append('opd.teacher_temperature must be positive')
    if float(policy.rollout.temperature) <= 0:
        errors.append('student rollout temperature must be positive')
    if float(config.algorithm.kl_ctrl.kl_coef) != 0.0:
        errors.append('OPD requires algorithm.kl_ctrl.kl_coef=0')

    if not config.actor_rollout_ref.model.path:
        errors.append('student checkpoint path is required')
    if not config.teacher.model.path:
        errors.append('teacher checkpoint path is required')
    if errors:
        raise ValueError('Invalid OPD configuration:\n- ' + '\n- '.join(errors))


@hydra.main(config_path='config', config_name='opd_trainer', version_base=None)
def main(config):
    validate_opd_config(config)
    seed = int(config.trainer.get('seed', 0))
    seed_everything(seed)
    if not ray.is_initialized():
        ray.init(runtime_env=build_seeded_runtime_env(config.trainer.runtime_env, seed))
    ray.get(main_task.remote(config))


@ray.remote
def main_task(config):
    # The task owns DataLoader shuffling; GPU actors seed themselves only after
    # their NCCL process group has been initialized.
    seed_everything(int(config.trainer.get('seed', 0)))
    from omegaconf import OmegaConf

    from verl.trainer.opd.ray_trainer import OPDTrainer
    from verl.trainer.ppo.ray_trainer import ResourcePoolManager
    from verl.trainer.roles import Role
    from verl.single_controller.ray import RayWorkerGroup
    from verl.utils import hf_tokenizer
    from verl.utils.fs import copy_local_path_from_hdfs
    from verl.workers.opd.fsdp_workers import (
        RobOPDActorRolloutWorker,
        FlowOPDActorRolloutWorker,
        RobOPDTeacherWorker,
    )

    OmegaConf.resolve(config)
    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)
    tokenizer = hf_tokenizer(local_path)

    global_pool_id = 'global_pool'
    role_worker_mapping = {
        Role.ActorRollout: ray.remote(
            FlowOPDActorRolloutWorker if config.actor_rollout_ref.model.action_mode == 'flow'
            else RobOPDActorRolloutWorker
        ),
        Role.Teacher: ray.remote(RobOPDTeacherWorker),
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
    reward_fn = OPDRewardManager(num_examine=0, config=config)
    val_reward_fn = OPDRewardManager(num_examine=1, config=config)
    trainer = OPDTrainer(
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


if __name__ == '__main__':
    main()
