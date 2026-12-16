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
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import os
import random
import shutil
from collections import defaultdict, Counter
from dataclasses import dataclass, field
from pprint import pprint
from typing import Type
import uuid
from omegaconf import OmegaConf, open_dict
import numpy as np
from codetiming import Timer

from verl.single_controller.base import Worker
from verl.single_controller.ray import RayResourcePool, RayWorkerGroup, RayClassWithInitArgs
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.roles import Role
from verl.utils.dataset.rob_dataset import BufferedDataLoader

WorkerType = Type[Worker]


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    Mapping
    """
    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1 that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(process_on_nodes=process_on_nodes,
                                            use_gpu=True,
                                            max_colocate_count=1,
                                            name_prefix=resource_pool_name)
            self.resource_pool_dict[resource_pool_name] = resource_pool

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]


import torch
from verl.utils.torch_functional import masked_mean


def seed_everything(seed):
    """Seed RNGs without changing the base TRAIN_SEED or forcing deterministic kernels."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def seed_ray_worker():
    """Ray runtime-env hook executed before each task or actor starts."""
    seed_everything(int(os.environ.get('TRAIN_SEED', '0')))


def build_seeded_runtime_env(runtime_env_path, seed):
    """Pass trainer.seed to Ray processes as the immutable base TRAIN_SEED."""
    runtime_env = {}
    if os.path.isfile(str(runtime_env_path)):
        with open(str(runtime_env_path), 'r', encoding='utf-8') as handle:
            runtime_env = json.load(handle)
    env_vars = runtime_env.setdefault('env_vars', {})
    env_vars.setdefault('TOKENIZERS_PARALLELISM', 'true')
    env_vars.setdefault('NCCL_DEBUG', 'WARN')
    env_vars['TRAIN_SEED'] = str(int(seed))
    env_vars['PYTHONHASHSEED'] = str(int(seed))
    # Do not seed via worker_process_setup_hook: importing torch there can
    # initialize CUDA before Ray assigns each actor its visible device.
    return runtime_env


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty='kl', action_token_len=7, action_chunks_len=8):
    responses = data.batch['responses']
    
    traj_length = responses.size(1)  
    token_level_scores = data.batch['token_level_scores']
    batch_size = data.batch.batch_size[0]
    #attention_mask = data.batch['attention_mask']
    finish_step = torch.ceil(data.batch['finish_step'] / action_chunks_len).long()
    
    steps = torch.arange(traj_length, device=data.batch['responses'].device)  # (traj_len,)
    steps_expanded = steps.unsqueeze(0).expand(data.batch['responses'].size(0), -1)
    response_mask = steps_expanded < finish_step.unsqueeze(1)  # (batch_size, traj_len)

    # compute kl between ref_policy and current policy
    if 'ref_log_prob' in data.batch.keys():
        kld = core_algos.kl_penalty(data.batch['old_log_probs'], data.batch['ref_log_prob'],
                                    kl_penalty=kl_penalty)  # (batch_size, response_length)
        kld = kld * response_mask
        beta = kl_ctrl.value
    else:
        beta = 0
        kld = torch.zeros_like(response_mask, dtype=torch.float32)

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch['token_level_rewards'] = token_level_rewards

    metrics = {'critic/kl': current_kl, 'critic/kl_coeff': beta}

    return data, metrics


def compute_advantage(data: DataProto, gamma, lam, adv_estimator, config):

    # responses = data.batch['responses']
    # response_length = responses.size(1) *  responses.size(2)
    # # attention_mask = data.batch['attention_mask']
    # finish_step = data.batch['finish_step'] * config.actor_rollout_ref.model.action_token_len 
    # steps = torch.arange(response_length, device=data.batch['responses'].device)  # (traj_len,)
    # steps_expanded = steps.unsqueeze(0).expand(data.batch['responses'].size(0), -1)
    # response_mask = steps_expanded < finish_step.unsqueeze(1)  # (batch_size, traj_len)

    # token_level_rewards = data.batch['token_level_rewards'] if 'token_level_rewards' in list(data.batch.keys()) else data.batch['token_level_scores']

    # TODO: add other ways to estimate advantages
    if adv_estimator == 'rloo':
        # prompt_ids = data.batch['prompts']
        # prompt_length = prompt_ids.shape[-1]
        # valid_response_length = data.batch['attention_mask'][:,prompt_length:].sum(-1)
        advantages, returns = core_algos.compute_rloo_returns(data=data,
                                                eos_mask=response_mask,n_samples=config.data.n_samples, config=config)
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
        
    elif adv_estimator == 'gae':
        values = data.batch['old_values']
        responses = data.batch['responses']
        response_length = responses.size(1)
        token_level_rewards = data.batch['token_level_rewards']

        finish_step = torch.ceil(data.batch['finish_step'] / config.actor_rollout_ref.model.action_chunks_len).long()
        steps = torch.arange(response_length, device=data.batch['responses'].device)  # (traj_len,)
        steps_expanded = steps.unsqueeze(0).expand(data.batch['responses'].size(0), -1)
        response_mask = steps_expanded < finish_step.unsqueeze(1)  # (batch_size, traj_len)

        # TODO: validation LIBERO with/without masked GAE.
        advantages, returns = core_algos.compute_gae_advantage_return(token_level_rewards=token_level_rewards,
                                                                      values=values,
                                                                      eos_mask=response_mask,
                                                                      gamma=gamma,
                                                                      lam=lam,
                                                                      bootstrap=config.actor_rollout_ref.rollout.bootstrap)
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
        
    elif adv_estimator == 'grpo':
        token_level_rewards = data.batch['token_level_rewards']
        index = data.non_tensor_batch['uid']
        responses = data.batch['responses']
        response_length = responses.size(1) *  responses.size(2)
        finish_step = data.batch['finish_step'] * config.actor_rollout_ref.model.action_token_len 
        steps = torch.arange(response_length, device=data.batch['responses'].device)  # (traj_len,)
        steps_expanded = steps.unsqueeze(0).expand(data.batch['responses'].size(0), -1)
        response_mask = steps_expanded < finish_step.unsqueeze(1)  # (batch_size, traj_len)
        advantages, returns = core_algos.compute_grpo_outcome_advantage(token_level_rewards=token_level_rewards,
                                                                        eos_mask=response_mask,
                                                                        index=index)
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
        
    elif adv_estimator == 'reinforce_plus_plus':
        token_level_rewards = data.batch['token_level_rewards']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        response_mask = attention_mask[:, -response_length:]
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=token_level_rewards, eos_mask=response_mask, gamma=gamma)
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
        
    elif adv_estimator == 'remax':
        token_level_rewards = data.batch['token_level_rewards']
        index = data.non_tensor_batch['uid']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        response_mask = attention_mask[:, -response_length:]

        reward_baselines = data.batch['reward_baselines']

        advantages, returns = core_algos.compute_remax_outcome_advantage(token_level_rewards=token_level_rewards,
                                                                         reward_baselines=reward_baselines,
                                                                         eos_mask=response_mask)

        data.batch['advantages'] = advantages
        data.batch['returns'] = returns

    else:
        raise NotImplementedError
    return data


def reduce_metrics(metrics: dict):
    for key, val in metrics.items():
        metrics[key] = np.mean(val)
    return metrics


def compute_data_metrics(batch,config):
    # TODO: add response length
    sequence_score = batch.batch['token_level_scores']
    sequence_reward = batch.batch['token_level_rewards']
    advantages = batch.batch['advantages']
    returns = batch.batch['returns']
    # Reduce optional action/candidate dimensions to step-level metrics [B, T].
    while sequence_score.dim() > 2:
        sequence_score = sequence_score.sum(-1)
    while sequence_reward.dim() > 2:
        sequence_reward = sequence_reward.sum(-1)
    while advantages.dim() > 2:
        advantages = advantages.sum(-1)
    while returns.dim() > 2:
        returns = returns.sum(-1)
    sequence_score = sequence_score.sum(-1)
    sequence_reward = sequence_reward.sum(-1)
    #add
    finish_step = torch.ceil(batch.batch['finish_step'] / config.actor_rollout_ref.model.action_chunks_len).long()
    steps = torch.arange(batch.batch['responses'].size(1), device=advantages.device)  # (traj_len,)
    steps_expanded = steps.unsqueeze(0).expand(batch.batch['responses'].size(0), -1)
    response_mask = steps_expanded < finish_step.unsqueeze(1)  # (batch_size, traj_len)
    
    metrics = {
        # score
        'critic/score/mean': torch.mean(sequence_score).detach().item(),
        'critic/score/max': torch.max(sequence_score).detach().item(),
        'critic/score/min': torch.min(sequence_score).detach().item(),
        # reward
        'critic/rewards/mean': torch.mean(sequence_reward).detach().item(),
        'critic/rewards/max': torch.max(sequence_reward).detach().item(),
        'critic/rewards/min': torch.min(sequence_reward).detach().item(),
        # adv
        'critic/advantages/mean': masked_mean(advantages, response_mask).detach().item(),
        'critic/advantages/max': torch.max(advantages[response_mask.bool()]).detach().item(),
        'critic/advantages/min': torch.min(advantages[response_mask.bool()]).detach().item(),
        # returns
        'critic/returns/mean': masked_mean(returns, response_mask).detach().item(),
        'critic/returns/max': torch.max(returns[response_mask.bool()]).detach().item(),
        'critic/returns/min': torch.min(returns[response_mask.bool()]).detach().item(),
        # response length
  
    }
    return metrics

class RobotTrainerBase(object):
    wandb_group = None  # Algorithm suffix of the W&B group <task_suite_name>_<rl|opd|reopd>; RL, OPD and ReOPD share one project.

    def __init__(self,
                 config,
                 tokenizer,
                 role_worker_mapping: dict[Role, WorkerType],
                 resource_pool_manager: ResourcePoolManager,
                 ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
                 reward_fn=None,
                 val_reward_fn=None):


        self.tokenizer = tokenizer
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, 'Currently, only support hybrid engine'

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f'{role_worker_mapping.keys()}'

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping and config.algorithm.kl_ctrl.kl_coef > 0
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls

        # define KL control
        if self.use_reference_policy:
            if config.algorithm.kl_ctrl.type == 'fixed':
                self.kl_ctrl = core_algos.FixedKLController(kl_coef=config.algorithm.kl_ctrl.kl_coef)
            elif config.algorithm.kl_ctrl.type == 'adaptive':
                assert config.algorithm.kl_ctrl.horizon > 0, f'horizon must be larger than 0. Got {config.critic.kl_ctrl.horizon}'
                self.kl_ctrl = core_algos.AdaptiveKLController(init_kl_coef=config.algorithm.kl_ctrl.kl_coef,
                                                               target_kl=config.algorithm.kl_ctrl.target_kl,
                                                               horizon=config.algorithm.kl_ctrl.horizon)
            else:
                raise NotImplementedError
        else:
            self.kl_ctrl = core_algos.FixedKLController(kl_coef=0.)

        self.save_best_metric = self.config.trainer.get('save_best_metric', 'val/test_score/all')
        self.save_best_after_step = self.config.trainer.get('save_best_after_step', 0)
        self.best_val_score = None
        self.best_checkpoint_step = None
        self.best_checkpoint_paths = None
        self._last_saved_checkpoint_step = None
        self._last_saved_checkpoint_paths = None
        self._next_epoch = 0
        self._resume_state = None
        self._wandb_resume_mode = self.config.trainer.get('wandb_resume', 'new')
        self._configure_resume()

        self._create_dataloader()

    def _configure_resume(self):
        checkpoint = self.config.trainer.get('resume_from')
        if not checkpoint:
            return
        state_path = os.path.join(checkpoint, 'trainer_state.pt')
        if not os.path.isfile(state_path):
            raise ValueError(
                f'{checkpoint} has no trainer_state.pt. Model-only checkpoints support warm starts, '
                'not optimizer/trainer resume.'
            )
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        if state['version'] != 1 or state['trainer_type'] != type(self).__name__:
            raise ValueError('Checkpoint trainer type/version does not match this run.')
        if self.use_rm or self.use_reference_policy:
            raise ValueError('Robot training resume currently requires reward models and reference KL to be disabled.')
        from pathlib import Path
        world_size = int(self.config.trainer.nnodes) * int(self.config.trainer.n_gpus_per_node)
        if state['world_size'] != world_size:
            raise ValueError('Resume requires the same FSDP world size as the checkpoint.')
        for rank in range(world_size):
            if not (Path(checkpoint) / f'training_state_rank_{rank}.pt').is_file():
                raise ValueError(f'Checkpoint is missing training state for rank {rank}.')
        current_optim = OmegaConf.to_container(self.config.actor_rollout_ref.actor.optim, resolve=True)
        saved_optim = state['optimizer_config']
        for key in set(current_optim) | set(saved_optim):
            if key != 'total_training_steps' and current_optim.get(key) != saved_optim.get(key):
                raise ValueError(f'Resume optimizer setting differs from checkpoint: {key}. Use training_config.yaml.')
        from verl.utils.tracking import resolve_wandb_resume
        self._wandb_resume_mode = resolve_wandb_resume(
            self.config.trainer.project_name, state.get('wandb'), state['global_step'],
            self.config.trainer.wandb_mode, self._wandb_resume_mode,
        )
        from verl.trainer.resume import resume_experiment_name, update_resume_experiment_name
        saved_config = OmegaConf.load(Path(checkpoint) / 'training_config.yaml')
        source_name = update_resume_experiment_name(
            saved_config, self.config,
            fusion_steps=state.get('algorithm', {}).get('fusion_weights', {}).get('total_steps'),
        )
        parent = Path(self.config.trainer.default_local_dir).parent.parent
        suffix = 1
        while True:
            branch_name = resume_experiment_name(source_name, state['global_step'], attempt=suffix)
            branch = parent / branch_name
            try:
                branch.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                suffix += 1
        with open_dict(self.config):
            self.config.trainer.wandb_resume = self._wandb_resume_mode
            self.config.trainer.experiment_name = branch_name
            self.config.trainer.default_local_dir = str(branch / 'model_save')
            self.config.actor_rollout_ref.rollout.experiment_name = branch_name
        (branch / 'wandb').mkdir()
        os.environ['WANDB_DIR'] = str(branch / 'wandb')
        os.environ['ROLLOUT_DIR'] = str(branch / 'rollouts')
        print(f"Resuming step {state['global_step']} into a separate branch: {branch}", flush=True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.model.path = str(checkpoint)
            self.config.actor_rollout_ref.rollout.pretrained_checkpoint = str(checkpoint)
            self.config.actor_rollout_ref.rollout.data_status = os.path.join(checkpoint, 'statistics.json')
        self._resume_state = state

    def _algorithm_checkpoint_state(self):
        return {}

    def _load_algorithm_checkpoint_state(self, state):
        pass

    def _save_trainer_state(self, step, checkpoint_paths):
        if not self.config.trainer.get('save_training_state', True) or OmegaConf.select(
            self.config, 'actor_rollout_ref.model.lora_rank', default=0,
        ) > 0:
            return
        from verl.utils.training_utils import atomic_torch_save, capture_rng_state

        actor_path = checkpoint_paths['actor']
        snapshot = OmegaConf.to_container(self.config, resolve=True)
        snapshot['trainer']['resume_from'] = None
        OmegaConf.save(OmegaConf.create(snapshot), os.path.join(actor_path, 'training_config.yaml'))
        atomic_torch_save({
            'version': 1,
            'trainer_type': type(self).__name__,
            'global_step': step,
            'world_size': int(snapshot['trainer'].get('nnodes', 1)) * int(snapshot['trainer'].get('n_gpus_per_node', 1)),
            'next_epoch': self._next_epoch,
            'optimizer_config': snapshot['actor_rollout_ref']['actor']['optim'],
            'best_val_score': self.best_val_score,
            'best_checkpoint_step': self.best_checkpoint_step,
            'best_checkpoint_paths': self.best_checkpoint_paths,
            'kl_ctrl': vars(self.kl_ctrl).copy(),
            'algorithm': self._algorithm_checkpoint_state(),
            'rng': capture_rng_state(),
            'wandb': self._logger.wandb_state,
        }, os.path.join(actor_path, 'trainer_state.pt'))
        latest = os.path.join(self.config.trainer.default_local_dir, 'latest_checkpoint.json')
        with open(latest + '.tmp', 'w', encoding='utf-8') as handle:
            json.dump({'step': step, 'paths': checkpoint_paths}, handle, indent=2)
        os.replace(latest + '.tmp', latest)

    def _prepare_training_batch(self, batch, metrics):
        """Attach the algorithm-specific rewards and advantages before the actor update."""
        raise NotImplementedError

    def _create_dataloader(self):   # next fix
        import math
        from torch.utils.data import DataLoader, ConcatDataset
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.dataset.rob_dataset import LIBERO_Dataset, Robotwin_Dataset, collate_fn
        from transformers import AutoProcessor
        self.processor = AutoProcessor.from_pretrained(self.config.actor_rollout_ref.model.path, local_files_only=True)
        if "libero" in self.config.data.task_suite_name:
            self.train_dataset = LIBERO_Dataset(self.config.data.task_suite_name,
                                                num_trials_per_task=self.config.data.num_trials_per_task,
                                                train_val ="train")
            self.val_dataset = LIBERO_Dataset(self.config.data.task_suite_name,
                                            num_trials_per_task=self.config.data.num_trials_per_task,
                                            train_val ="valid")

        elif "robotwin" in self.config.data.task_suite_name:
            # (cjh) We assume here that data set names are "robotwin_{task_name}" or "robotwin_all"
            self.train_dataset = Robotwin_Dataset(self.config.data.task_suite_name,
                                                  num_trials_per_task=self.config.data.num_trials_per_task,train_val ="train")
            self.val_dataset = Robotwin_Dataset(self.config.data.task_suite_name,
                                                num_trials_per_task=self.config.data.num_trials_per_task,train_val ="valid")
        else:
            raise ValueError(f'Unsupported task suite name: {self.config.data.task_suite_name}')

        train_batch_size = int(self.config.data.train_batch_size * self.config.data.oversample_factor)
        val_batch_size = self.config.data.val_batch_size
        # When dataset is smaller than batch_size (e.g. LIBERO 500 samples), repeat dataset so full batch can be used
        if len(self.train_dataset) < train_batch_size:
            n_repeat = math.ceil(train_batch_size / len(self.train_dataset))
            original_len = len(self.train_dataset)
            self.train_dataset = ConcatDataset([self.train_dataset] * n_repeat)
            print(f'train dataset repeated {n_repeat}x (original len={original_len} -> {len(self.train_dataset)}) to support batch_size={train_batch_size}')
        if len(self.val_dataset) < val_batch_size:
            n_repeat = math.ceil(val_batch_size / len(self.val_dataset))
            original_len = len(self.val_dataset)
            self.val_dataset = ConcatDataset([self.val_dataset] * n_repeat)
            print(f'val dataset repeated {n_repeat}x (original len={original_len} -> {len(self.val_dataset)}) to support val_batch_size={val_batch_size}')

        self.train_dataloader = BufferedDataLoader(DataLoader(dataset=self.train_dataset,
                                           batch_size=train_batch_size,
                                           shuffle=True,
                                           drop_last=True,
                                           collate_fn=collate_fn))
        self.val_dataloader = DataLoader(dataset=self.val_dataset,
                                         batch_size=val_batch_size,
                                         shuffle=False,
                                         drop_last=True,
                                         collate_fn=collate_fn)

        assert len(self.train_dataloader) >= 1
        assert len(self.val_dataloader) >= 1

        print(f'Size of train dataloader: {len(self.train_dataloader)}')
        print(f'Size of val dataloader: {len(self.val_dataloader)}')

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs
        if self._resume_state is not None:
            # LambdaLR's warmup closure must use the original schedule horizon,
            # including when total_epochs is increased to extend a completed run.
            total_training_steps = self._resume_state['optimizer_config']['total_training_steps']

        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
            self.config.critic.optim.total_training_steps = total_training_steps

    def _validate(self, global_steps=0):
        reward_tensor_lst = []
        data_source_lst = []
        metric_dict = {}
        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)
           
            test_batch.meta_info = {
                'eos_token_id': self.tokenizer.eos_token_id,
                'pad_token_id': self.tokenizer.pad_token_id,
                'do_sample': False,
                'validate': True,
                "global_steps":global_steps
            }

            original_count = len(test_batch)
            pad_count = (-original_count) % self.actor_rollout_wg.world_size
            if pad_count:
                test_batch = DataProto.concat([test_batch, test_batch.slice(slice(0, pad_count))])
            test_output_gen_batch = self.actor_rollout_wg.generate_sequences(test_batch)
            if pad_count:
                test_batch = test_batch.slice(slice(0, original_count))
                test_output_gen_batch = test_output_gen_batch.slice(slice(0, original_count))
            print('validation generation end')

            test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            # for certain reward function (e.g. sandbox), the generation can overlap with reward
            verifier_score, reward_metrics, format_metrics, reward_format_metrics = self.val_reward_fn.verify(test_batch)
            reward_tensor=torch.tensor(verifier_score, dtype=torch.float32).unsqueeze(-1)

            for k, v in reward_metrics.items():
                metric_dict['test_reward/' + k] = v
                
            for k, v in format_metrics.items():
                metric_dict['format_acc/' + k] = v
                
            for k, v in reward_format_metrics.items():
                metric_dict['acc_wformat/' + k] = v
            reward_tensor_lst.append(reward_tensor)
            #data_source_lst.append(test_batch.non_tensor_batch.get('data_source', ['unknown'] * reward_tensor.shape[0]))
            #data_source_lst.append( [self.config.data.task_suite_name] * reward_tensor.shape[0])
            data_source_lst.append(test_batch.non_tensor_batch.get('data_source', [self.config.data.task_suite_name] * reward_tensor.shape[0]))

        reward_tensor = torch.cat(reward_tensor_lst, dim=0).sum(-1).cpu()  # (batch_size,)
        data_sources = np.concatenate(data_source_lst, axis=0)
        # evaluate test_score based on data source
        data_source_reward = {}
        for i in range(reward_tensor.shape[0]):
            data_source = data_sources[i]
            if data_source not in data_source_reward:
                data_source_reward[data_source] = []
            data_source_reward[data_source].append(reward_tensor[i].item())

        metric_dict = {}
        for data_source, rewards in data_source_reward.items():
            metric_dict[f'test_score/{data_source}'] = np.mean(rewards)

        metric_dict[f'test_score/all'] = reward_tensor.mean().item()

        return metric_dict

    def _get_checkpoint_paths(self, step):
        checkpoint_paths = {
            'actor': os.path.join(self.config.trainer.default_local_dir, 'actor', f'global_step_{step}')
        }
        if self.use_critic:
            checkpoint_paths['critic'] = os.path.join(self.config.trainer.default_local_dir, 'critic',
                                                      f'global_step_{step}')
        if self.use_rm:
            checkpoint_paths['prm'] = os.path.join(self.config.trainer.default_local_dir, 'prm',
                                                   f'global_step_{step}')
        return checkpoint_paths

    def _remove_checkpoint_paths(self, checkpoint_paths):
        if checkpoint_paths is None:
            return

        for local_path in checkpoint_paths.values():
            # A branch may reference its source run's best checkpoint. Retention
            # in the branch must never delete checkpoint files in that source.
            root = os.path.realpath(self.config.trainer.default_local_dir)
            if os.path.commonpath([root, os.path.realpath(local_path)]) == root and os.path.isdir(local_path):
                shutil.rmtree(local_path)

    def _save_checkpoint_bundle(self, step):
        if self._last_saved_checkpoint_step == step:
            self._save_trainer_state(step, self._last_saved_checkpoint_paths)
            return self._last_saved_checkpoint_paths

        checkpoint_paths = self._get_checkpoint_paths(step)
        self.actor_rollout_wg.save_checkpoint(
            checkpoint_paths['actor'], None, self.config.trainer.get('save_training_state', True),
        )

        if self.use_critic:
            self.critic_wg.save_checkpoint(checkpoint_paths['critic'], None)
        if self.use_rm and 'prm' in checkpoint_paths:
            self.rm_wg.save_checkpoint(checkpoint_paths['prm'], None)

        self._last_saved_checkpoint_step = step
        self._last_saved_checkpoint_paths = checkpoint_paths
        self._save_trainer_state(step, checkpoint_paths)
        return checkpoint_paths

    def _is_periodic_checkpoint_step(self, step):
        save_freq = self.config.trainer.get('save_freq', -1)
        return step is not None and step > 0 and save_freq > 0 and step % save_freq == 0

    def _maybe_save_periodic_checkpoint(self, current_step):
        if not self._is_periodic_checkpoint_step(current_step):
            return
        checkpoint_paths = self._save_checkpoint_bundle(current_step)
        self._prune_periodic_checkpoints()
        print(f"Saved periodic checkpoint at step {current_step}: {checkpoint_paths}", flush=True)

    def _prune_periodic_checkpoints(self):
        max_ckpts = self.config.trainer.get('max_ckpts')
        if max_ckpts is None or max_ckpts <= 0:
            return

        actor_dir = os.path.join(self.config.trainer.default_local_dir, 'actor')
        if not os.path.isdir(actor_dir):
            return
        periodic_steps = []
        for entry in os.scandir(actor_dir):
            suffix = entry.name.removeprefix('global_step_')
            if entry.is_dir() and entry.name.startswith('global_step_') and suffix.isdecimal():
                step = int(suffix)
                if self._is_periodic_checkpoint_step(step):
                    periodic_steps.append(step)

        for step in sorted(periodic_steps)[:-max_ckpts]:
            if step != self.best_checkpoint_step:
                self._remove_checkpoint_paths(self._get_checkpoint_paths(step))
                print(f"Removed old periodic checkpoint at step {step}", flush=True)

    def _maybe_save_best_checkpoint(self, current_step, val_metrics):
        metric_value = val_metrics.get(self.save_best_metric)
        if metric_value is None or np.isnan(metric_value):
            return
        if current_step < self.save_best_after_step:
            return
        if self.best_val_score is not None and metric_value < self.best_val_score:
            return

        previous_checkpoint_step = self.best_checkpoint_step
        previous_checkpoint_paths = self.best_checkpoint_paths
        self.best_val_score = float(metric_value)
        self.best_checkpoint_step = current_step
        self.best_checkpoint_paths = self._get_checkpoint_paths(current_step)
        checkpoint_paths = self._save_checkpoint_bundle(current_step)

        best_record_path = os.path.join(self.config.trainer.default_local_dir, 'best_checkpoint.json')
        with open(best_record_path, 'w', encoding='utf-8') as handle:
            json.dump({
                'step': current_step,
                'metric': self.save_best_metric,
                'score': self.best_val_score,
                'paths': checkpoint_paths,
            }, handle, indent=2)

        if (
            previous_checkpoint_paths != checkpoint_paths
            and not self._is_periodic_checkpoint_step(previous_checkpoint_step)
        ):
            self._remove_checkpoint_paths(previous_checkpoint_paths)
        self._prune_periodic_checkpoints()
        print(f"Saved new best checkpoint at step {current_step}: {self.save_best_metric}={metric_value:.6f}")



    def init_workers(self):
        """Init resource pool and worker group"""
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.ActorRollout],
                                                     config=self.config.actor_rollout_ref,
                                                     role='actor_rollout')
            self.resource_pool_to_cls[resource_pool]['actor_rollout'] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.config.algorithm.adv_estimator == 'gae':
            # resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            # critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            # self.resource_pool_to_cls[resource_pool]['critic'] = critic_cls
            self.use_critic = False
        elif self.config.algorithm.adv_estimator in ['rloo']:
            self.use_critic = False
        elif self.config.algorithm.adv_estimator in ['grpo']:
            self.use_critic = False
        elif self.config.algorithm.adv_estimator in ['reinforce_plus_plus']:
            self.use_critic = False
        else:
            raise NotImplementedError

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RefPolicy],
                                                  config=self.config.actor_rollout_ref,
                                                  role='ref')
            self.resource_pool_to_cls[resource_pool]['ref'] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]['rm'] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`. Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        self.wg_dicts = []
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            # keep the referece of WorkerDict to support ray >= 2.31. Ref: https://github.com/ray-project/ray/pull/45699
            self.wg_dicts.append(wg_dict)

        if self.use_critic:
            self.critic_wg = all_wg['critic']
            self.critic_wg.init_model()

        if self.use_reference_policy:
            self.ref_policy_wg = all_wg['ref']
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg['rm']
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg['actor_rollout']
        self.actor_rollout_wg.init_model()

    def fit(self):
        """
        The training loop of VLA-RL.
        """
        from verl.utils.tracking import Tracking
        from omegaconf import OmegaConf

        global_steps = 0
        if self._resume_state is not None:
            from verl.utils.training_utils import restore_rng_state

            state = self._resume_state
            global_steps = state['global_step']
            self._next_epoch = state['next_epoch']
            self.best_val_score = state['best_val_score']
            self.best_checkpoint_step = state['best_checkpoint_step']
            self.best_checkpoint_paths = state['best_checkpoint_paths']
            self.kl_ctrl.__dict__.update(state['kl_ctrl'])
            self._load_algorithm_checkpoint_state(state['algorithm'])

        logger = Tracking(project_name=self.config.trainer.project_name,
                          experiment_name=self.config.trainer.experiment_name,
                          group=f'{self.config.data.task_suite_name}_{self.wandb_group}' if self.wandb_group else None,
                          default_backend=self.config.trainer.logger,
                          local_dir=self.config.trainer.default_local_dir,
                          wandb_mode=self.config.trainer.wandb_mode,
                          resume_state=self._resume_state.get('wandb') if self._resume_state is not None else None,
                          resume_step=global_steps if self._resume_state is not None else None,
                          wandb_resume=self._wandb_resume_mode,
                          config=OmegaConf.to_container(self.config, resolve=True))
        self._logger = logger
        dp_size = self.actor_rollout_wg.world_size // self.config.actor_rollout_ref.rollout.tensor_model_parallel_size
        batch_size = self.config.data.train_batch_size
        n_samples = self.config.data.n_samples

        # perform validation before training
        # currently, we only support validation using the reward_function.
        initial_metrics = {}
        if self._resume_state is not None:
            initial_metrics['trainer/resume_step'] = global_steps
        if self.val_reward_fn is not None and (
            self._resume_state is not None or self.config.trainer.get('val_before_train', False)
        ):
            val_metrics = self._validate(global_steps=global_steps)
            val_metrics = {f'val/{key}': val for key, val in val_metrics.items()}
            pprint(f'Initial validation metrics: {val_metrics}')
            initial_metrics.update(val_metrics)
        if initial_metrics:
            logger.log(data=initial_metrics, step=global_steps)

            if self.config.trainer.get('val_only', False):
                logger.finish()
                return

        if self._resume_state is not None:
            # Initial validation must not advance the saved training RNG streams.
            # The checkpoint weights are already loaded; restore optimizer/RNG state
            # once, after validation, before the first resumed training update.
            self.actor_rollout_wg.load_training_state(self.config.trainer.resume_from)
            restore_rng_state(self._resume_state['rng'])
            print(f'Resumed checkpoint at step {global_steps}; next epoch {self._next_epoch}.', flush=True)

        for epoch in range(self._next_epoch, self.config.trainer.total_epochs):
            self.train_dataloader.start_new_epoch()
            # while True:
            valid_batch = []
            # buffer_batch = []

            # if self.train_dataloader.buffer_size() > 0:
            #     buffer_batch = self.train_dataloader.get_from_buffer(batch_size, self.actor_rollout_wg.world_size)
            metrics = defaultdict(list)
            metrics['timing/gen'] = 0
            metrics['timing/verify'] = 0
            metrics['timing/acc&trunc_filter'] = 0
            metrics['timing/filter_format_error'] = 0
            metrics['timing/compute_all_entropy'] = 0

            while len(valid_batch) < batch_size * n_samples:
                try:
                    batch_dict = self.train_dataloader.get_next_batch()
                except StopIteration:
                    break

                # generate a batch
                with Timer(name='gen', text="{name}: {seconds:.1f} seconds") as timer:

                    newbatch: DataProto = DataProto.from_single_dict(batch_dict)

                    # if len(buffer_batch) > 0:
                    #     newbatch = DataProto.concat([buffer_batch, newbatch])
                    #     buffer_batch = []

                    if "robotwin" in self.config.data.task_suite_name:
                        gen_batch = newbatch.select(batch_keys=['task_id', 'trial_id',"trial_seed"],
                                                    non_tensor_batch_keys={"task_suite_name"},
                                                    meta_info_keys={})
                    else:
                        gen_batch = newbatch.select(batch_keys=['task_id', 'trial_id'],
                                                    non_tensor_batch_keys={"task_suite_name"},
                                                    meta_info_keys={})

                    newbatch.non_tensor_batch['uid'] = np.array([str(uuid.uuid4()) for _ in range(len(newbatch.batch))],
                                                            dtype=object)

                    batch_lst = sum([[newbatch[i:i + 1] for _ in range(n_samples)] for i in range(len(newbatch))],
                                    [])

                    gen_batch.meta_info = {
                        'eos_token_id': self.tokenizer.eos_token_id,
                        'n_samples': n_samples,
                        'pad_token_id': self.tokenizer.pad_token_id,
                    }
                    
                    gen_batch_output = self.actor_rollout_wg.generate_sequences(prompts=gen_batch)
                    
                    roll_batch = DataProto.concat(batch_lst)
                    #roll_batch.pop(batch_keys=['input_ids', 'attention_mask', 'position_ids'])
                    roll_batch = roll_batch.union(gen_batch_output)

                metrics['timing/gen'] += timer.last
                
                
                # do accuracy filtering and score logging
                with Timer(name='verify', text="{name}: {seconds:.1f} seconds") as timer:
                    scores_tensor, reward_metrics, format_metrics, reward_format_metrics = self.reward_fn.verify(roll_batch)
                    for k, v in reward_metrics.items():
                        metrics['train_verify_score/' + k].append(v)
                        
                    for k, v in format_metrics.items():
                        metrics['format_score/' + k].append(v)
                        
                    for k, v in reward_format_metrics.items():
                        metrics['train_verify_score_wo_format/' + k].append(v)    
                        
                metrics['timing/verify'] += timer.last
                
                # do accuracy filtering and score logging
                with Timer(name='acc&trunc_filter', text="{name}: {seconds:.1f} seconds") as timer:
                    filtered_roll_batch = roll_batch
                    if self.config.data.filter_accuracy or self.config.data.filter_truncated:
                        filter_is_noop = (
                            self.config.data.filter_accuracy
                            and not self.config.data.filter_truncated
                            and self.config.data.accuracy_lower_bound <= 0
                            and self.config.data.accuracy_upper_bound >= 1
                        )
                        if filter_is_noop:
                            metrics['filter/noop'] = 1.0
                        else:
                            print(f"before filtering: {len(roll_batch)}")
                            filtered_roll_batch = self.filter(roll_batch.batch['acc'].unsqueeze(1), roll_batch, n_samples)
                            print(f"after filtering: {len(filtered_roll_batch)}")
                metrics['timing/acc&trunc_filter'] += timer.last

                
                if self.config.data.filter_warmup:
                    raise ValueError
                    # roll_batch_to_add = filtered_roll_batch if len(filtered_roll_batch) > 0 else roll_batch
                else:
                    roll_batch_to_add = filtered_roll_batch
                
                if len(valid_batch) == 0:
                    valid_batch = roll_batch_to_add
                else:
                    valid_batch = DataProto.concat([valid_batch, roll_batch_to_add])
                print(
                    f"collected {len(valid_batch)} / {batch_size * n_samples} rollouts and each prompt has {n_samples} responses")
                
            for k, v in reward_metrics.items():
                metrics['train_verify_score/' + k] = np.mean(metrics['train_verify_score/' + k])
                
            for k, v in format_metrics.items():
                metrics['format_score/' + k] = np.mean(metrics['format_score/' + k])
                
            for k, v in reward_format_metrics.items():
                metrics['train_verify_score_wo_format/' + k] = np.mean(metrics['train_verify_score_wo_format/' + k])
            
            batch = valid_batch
            print(f'rollout batch size: {len(batch)}')
            
            batch = self._prepare_training_batch(batch, metrics)

            # critic is disabled

            # implement critic warmup
            if self.config.trainer.critic_warmup <= global_steps:
                # update actor
                with Timer(name='update_actor', text="{name}: {seconds:.1f} seconds") as timer:
                    batch.meta_info['is_filtered'] = True
                    batch.meta_info['train_mode'] = False
                    actor_output = self.actor_rollout_wg.update_actor(batch)
                    # entropy_output = self.actor_rollout_wg.compute_entropy(data=batch)
                metrics['timing/update_actor'] = timer.last
                actor_output_metrics = reduce_metrics(actor_output.meta_info['metrics'])
                # entropy_output_metrics = reduce_metrics(entropy_output.meta_info['metrics'])
                metrics.update(actor_output_metrics)
                # metrics.update(entropy_output_metrics)
            # validate
            current_step = global_steps + 1
            self._next_epoch = epoch + 1
            val_metrics = None
            test_freq = self.config.trainer.test_freq
            if self.val_reward_fn is not None and (
                (test_freq > 0 and current_step % test_freq == 0)
                or self._next_epoch == self.config.trainer.total_epochs
            ):
                with Timer(name='testing', text="{name}: {seconds:.1f} seconds") as timer:
                    val_metrics = self._validate(global_steps=current_step)
                    val_metrics = {f'val/{key}': val for key, val in val_metrics.items()}
                metrics['timing/testing'] = timer.last
                metrics.update(val_metrics)

            # collect metrics
            with Timer(name='logging1', text="{name}: {seconds:.1f} seconds") as timer:
                data_metrics = compute_data_metrics(batch=batch, config = self.config)
            with Timer(name='logging2', text="{name}: {seconds:.1f} seconds") as timer:
                metrics.update(data_metrics)
            with Timer(name='logging3', text="{name}: {seconds:.1f} seconds") as timer:
                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=current_step)

            global_steps = current_step
            # Log one complete metric row before snapshotting its training state.
            if val_metrics is not None:
                self._maybe_save_best_checkpoint(current_step=current_step, val_metrics=val_metrics)
            self._maybe_save_periodic_checkpoint(current_step)

            # lr_half_step = self.config.trainer.get('lr_half_step', -1)
            # if lr_half_step > 0 and global_steps == lr_half_step:
            #     self.actor_rollout_wg.set_lr_scale(0.7)

        if (
            global_steps > 0
            and self.config.trainer.get('save_final_checkpoint', False)
        ):
            if self.best_checkpoint_step == global_steps:
                final_paths = self.best_checkpoint_paths
            else:
                final_paths = self._save_checkpoint_bundle(global_steps)
            print(
                f"Saved final checkpoint at step {global_steps}: {final_paths}",
                flush=True,
            )

        # Finish inside the Ray task so its last metrics are committed before exit.
        logger.finish()

    def filter_format(self, reward_tensor, batch, n_samples):
        """
        Filter responses based on accuracy and truncation criteria.
        
        Args:
            reward_tensor: Tensor containing accuracy scores
            batch: DataProto batch containing responses
            n_samples: Number of responses per prompt
        
        Returns:
            DataProto: Filtered batch
        """
        if self.config.data.filter_format:
            reward_matrix = reward_tensor.sum(-1).reshape(-1, n_samples)
            acc_tensor = torch.mean(reward_matrix, dim=-1)
            counts = Counter(acc_tensor.tolist())
            print("Format distribution:", " ".join(f"{k:.2f}:{v}" for k, v in sorted(counts.items())))

            acc_mask = (acc_tensor >= 1)
        else:
            # If accuracy filtering disabled, keep all samples
            acc_mask = torch.ones(len(batch) // n_samples, dtype=torch.bool, device=reward_tensor.device)
        # Then do truncation filtering if enabled

        # Combine both masks
        combined_mask = acc_mask

        # Expand mask to cover all samples for each prompt
        final_mask = combined_mask.repeat_interleave(n_samples)

        # Apply the mask to the batch
        filtered_batch = batch.slice(final_mask)

        print(f"Filtered format batch size: {len(filtered_batch)} (from original size: {len(batch)})")
        
        return filtered_batch

    def filter(self, reward_tensor, batch, n_samples):
        """
        Filter responses based on accuracy and truncation criteria.
        
        Args:
            reward_tensor: Tensor containing accuracy scores
            batch: DataProto batch containing responses
            n_samples: Number of responses per prompt
        
        Returns:
            DataProto: Filtered batch
        """
        # First do accuracy filtering if enabled
        if self.config.data.filter_accuracy:
            reward_matrix = reward_tensor.sum(-1).reshape(-1, n_samples)
            acc_tensor = torch.mean(reward_matrix, dim=-1)
            counts = Counter(acc_tensor.tolist())
            print("Accuracy distribution:", " ".join(f"{k:.2f}:{v}" for k, v in sorted(counts.items())))

            acc_mask = (acc_tensor >= self.config.data.accuracy_lower_bound) & (
                        acc_tensor <= self.config.data.accuracy_upper_bound)
        else:
            # If accuracy filtering disabled, keep all samples
            acc_mask = torch.ones(len(batch) // n_samples, dtype=torch.bool, device=reward_tensor.device)
        # Then do truncation filtering if enabled
        if self.config.data.filter_truncated:
            responses = batch.batch['responses']
            attention_mask = batch.batch['attention_mask']
            response_mask = attention_mask[:, -responses.size(1):]

            # Calculate response lengths
            response_lengths = response_mask.sum(-1)  # (batch_size,)
            response_lengths = response_lengths.reshape(-1, n_samples)  # (num_prompts, n_samples)

            # Get max possible length from config
            max_len = self.config.data.max_response_length

            # Check if any response in the group hits max length (indicating possible truncation)
            has_truncated = (response_lengths >= max_len).any(dim=-1)

            # Print distribution of truncated vs non-truncated
            truncated_counts = Counter(has_truncated.tolist())
            print("Truncation distribution:", 
                f"Truncated: {truncated_counts[True] if True in truncated_counts else 0}, "
                f"Non-truncated: {truncated_counts[False] if False in truncated_counts else 0}")
            # Keep only prompts where no response was truncated
            trunc_mask = ~has_truncated
        else:
            # If truncation filtering disabled, keep all samples
            trunc_mask = torch.ones(len(batch) // n_samples, dtype=torch.bool, device=reward_tensor.device)

        # Combine both masks
        combined_mask = acc_mask & trunc_mask

        # Expand mask to cover all samples for each prompt
        final_mask = combined_mask.repeat_interleave(n_samples)

        # Apply the mask to the batch
        filtered_batch = batch.slice(final_mask)

        print(f"Filtered batch size: {len(filtered_batch)} (from original size: {len(batch)})")
        return filtered_batch

    def add_to_buffer(self, batch, batch_size, n_samples):
        buffer_length = len(batch) // n_samples - batch_size
        # buffer_batch = batch.slice(range(batch_size * n_samples, (buffer_length + batch_size) * n_samples, n_samples))
        # # notice that we only add prompts to buffer, and slicing strategy should be exactly consistent to what is in ray_trainer.py
        # buffer_batch = buffer_batch.select(batch_keys=['input_ids', 'attention_mask', 'position_ids'])
        # buffer_batch.slice_batch(start=0, length=self.config.data.max_prompt_length, dim=1)
        buffer_mask = torch.ones(buffer_length + batch_size, dtype=torch.bool)
        buffer_mask[batch_size:] = False
        buffer_mask = buffer_mask.repeat_interleave(n_samples)
        batch = batch.slice(buffer_mask)
        # self.train_dataloader.add_to_buffer(buffer_batch)
        return batch


class RLTrainer(RobotTrainerBase):
    """Robot policy trainer for RL/PPO."""

    wandb_group = 'rl'

    def _prepare_training_batch(self, batch, metrics):
        if self.use_reference_policy:
            with Timer(name='ref', text="{name}: {seconds:.1f} seconds") as timer:
                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                batch = batch.union(ref_log_prob)
            metrics['timing/ref'] = timer.last

        with Timer(name='reward', text="{name}: {seconds:.1f} seconds") as timer:
            if self.use_rm:
                # Preserve the current robot-RL behavior: model-based RM execution has
                # not been implemented in this loop yet.
                raise ValueError("Robot RL reward-model execution is not implemented.")
        metrics['timing/reward_model'] = timer.last

        with Timer(name='adv', text="{name}: {seconds:.1f} seconds") as timer:
            reward_tensor_dict, reward_metrics = self.reward_fn(batch)
            batch.batch['token_level_scores'] = reward_tensor_dict['all']
            for key, value in reward_metrics.items():
                metrics['train_reward/' + key] = value
            for key, value in reward_tensor_dict.items():
                batch.batch[key] = value

            batch, kl_metrics = apply_kl_penalty(
                batch,
                kl_ctrl=self.kl_ctrl,
                kl_penalty=self.config.algorithm.kl_penalty,
                action_token_len=self.config.actor_rollout_ref.model.action_token_len,
                action_chunks_len=self.config.actor_rollout_ref.model.action_chunks_len,
            )
            metrics.update(kl_metrics)
            batch = compute_advantage(
                batch,
                self.config.algorithm.gamma,
                self.config.algorithm.lam,
                adv_estimator=self.config.algorithm.adv_estimator,
                config=self.config,
            )
        metrics['timing/adv'] = timer.last
        return batch
