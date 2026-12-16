# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""

from verl.trainer.ppo.ray_trainer import RLTrainer, build_seeded_runtime_env, seed_everything
from verl.trainer.robot_reward import RLRewardManager
import warnings
warnings.filterwarnings("ignore", message="Batch mode enable graph is only supported with num_graph_seeds==1")

import ray
import hydra


@hydra.main(config_path='config', config_name='ppo_trainer', version_base=None)
def main(config):
    if config.actor_rollout_ref.actor.optim.get('adam_dtype', 'fp32') not in ('bf16', 'fp32'):
        raise ValueError('actor_rollout_ref.actor.optim.adam_dtype must be bf16 or fp32')
    seed = int(config.trainer.get('seed', 0))
    seed_everything(seed)
    if not ray.is_initialized():
        ray.init(runtime_env=build_seeded_runtime_env(config.trainer.runtime_env, seed))

    ray.get(main_task.remote(config))


@ray.remote
def main_task(config):
    seed_everything(int(config.trainer.get('seed', 0)))
    from verl.utils.fs import copy_local_path_from_hdfs
    # print initial config
    from pprint import pprint
    from omegaconf import OmegaConf
    from verl.utils.vla_utils import is_flow_action_mode, validate_vla_action_mode
    model_config = config.actor_rollout_ref.model
    validate_vla_action_mode(model_config.vla, model_config.action_mode)
    use_flow = is_flow_action_mode(model_config)
    if use_flow:
        if config.actor_rollout_ref.actor.strategy != 'fsdp':
            raise ValueError('Flow RL requires the FSDP backend.')
        if float(config.algorithm.kl_ctrl.kl_coef) != 0.0:
            raise ValueError('Flow transition PPO requires algorithm.kl_ctrl.kl_coef=0.')
    pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
    OmegaConf.resolve(config)

    # download the checkpoint from hdfs
    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)

    # instantiate tokenizer
    from verl.utils import hf_tokenizer
    tokenizer = hf_tokenizer(local_path)

    # define worker classes
    if config.actor_rollout_ref.actor.strategy == 'fsdp':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.fsdp_workers import CriticWorker, get_policy_worker_class
        policy_worker_cls = get_policy_worker_class(model_config.vla)
        from verl.single_controller.ray import RayWorkerGroup
        ray_worker_group_cls = RayWorkerGroup

    elif config.actor_rollout_ref.actor.strategy == 'megatron':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.megatron_workers import CriticWorker, RobActorRolloutRefWorker
        policy_worker_cls = RobActorRolloutRefWorker
        from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
        ray_worker_group_cls = NVMegatronRayWorkerGroup

    else:
        raise NotImplementedError

    from verl.trainer.ppo.ray_trainer import ResourcePoolManager
    from verl.trainer.roles import Role

    role_worker_mapping = {
        Role.ActorRollout: ray.remote(policy_worker_cls),
        Role.Critic: ray.remote(CriticWorker),
        Role.RefPolicy: ray.remote(policy_worker_cls)
    }

    global_pool_id = 'global_pool'
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.Critic: global_pool_id,
        Role.RefPolicy: global_pool_id,
    }

    # we should adopt a multi-source reward function here
    # - for rule-based rm, we directly call a reward score
    # - for model-based rm, we call a model
    # - for code related prompt, we send to a sandbox if there are test cases
    # - finally, we combine all the rewards together
    # - The reward type depends on the tag of the data
    if config.reward_model.enable and config.reward_model.rm_coef!=0.:
        if config.reward_model.rm_type == 'normal':
            if config.reward_model.strategy == 'fsdp':
                from verl.workers.fsdp_workers import RewardModelWorker
            elif config.reward_model.strategy == 'megatron':
                from verl.workers.megatron_workers import RewardModelWorker
            else:
                raise NotImplementedError
            role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
        elif config.reward_model.rm_type == 'prime':
            from verl.workers.fsdp_workers import PRIMERewardModelWorker
            role_worker_mapping[Role.RewardModel] = ray.remote(PRIMERewardModelWorker)
        else:
            raise NotImplementedError
        mapping[Role.RewardModel] = global_pool_id

    reward_fn = RLRewardManager(num_examine=0, config=config)

    # Note that we always use function-based RM for validation
    val_reward_fn = RLRewardManager(num_examine=1, config=config)

    resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

    trainer = RLTrainer(config=config,
                            tokenizer=tokenizer,
                            role_worker_mapping=role_worker_mapping,
                            resource_pool_manager=resource_pool_manager,
                            ray_worker_group_cls=ray_worker_group_cls,
                            reward_fn=reward_fn,
                            val_reward_fn=val_reward_fn)
    trainer.init_workers()
    trainer.fit()


if __name__ == '__main__':
    main()
