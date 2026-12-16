"""FSDP workers exposed only by the OPD entrypoint."""

from collections import defaultdict
import os

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from verl import DataProto
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, register
from verl.trainer.opd import core_algos
from verl.trainer.opd.contracts import (
    OPD_SECOND_RM_SCORES,
    OPD_SECOND_STUDENT_LOG_PROBS,
    OPD_SECOND_TEACHER_TRANSITION_MEAN,
    OPD_SECOND_TRANSITION_MEAN,
    OPD_SECOND_TRANSITION_STD,
    OPD_STUDENT_SAMPLED_LOG_PROBS,
    OPD_TEACHER_SAMPLED_LOG_PROBS,
    OPD_TEACHER_TRANSITION_MEAN,
    OPD_TRANSITION_MEAN,
    OPD_TRANSITION_STD,
)
from verl.utils.fsdp_utils import (
    get_fsdp_wrap_policy_vlm,
    init_fn,
    load_fsdp_param_and_grad,
    offload_fsdp_param_and_grad,
)
from verl.utils.import_utils import import_external_libs
from verl.utils.vla_utils.action_tokens import (
    extract_action_bins,
    get_model_embedding_rows,
    validate_action_token_range,
)
from verl.workers.fsdp_workers import RobActorRolloutRefWorker, FlowActorRolloutRefWorker, get_flow_fsdp_wrap_policy
from verl.workers.opd.actor import RobDataParallelOPDActor, FlowDataParallelOPDActor
from verl.workers.opd.rollout import RobOPDRollout, FlowOPDRollout


class OPDStudentWorkerMixin:
    """Initialize teacher configuration and reproducible per-rank OPD streams."""

    def __init__(self, config, role, opd_config, teacher_config):
        """Keep algorithm setup independent of the selected action worker."""
        self.opd_config = opd_config
        self.teacher_config = teacher_config
        super().__init__(config=config, role=role)
        # Per-rank RNG initialization is owned by the base action worker.


class RobOPDActorRolloutWorker(OPDStudentWorkerMixin, RobActorRolloutRefWorker):
    """OFT student actor/rollout worker with OPD-only RPCs."""

    def _create_actor(self):
        return RobDataParallelOPDActor(
            config=self.config.actor,
            processor=self.processor,
            actor_module=self.actor_module_fsdp,
            actor_optimizer=self.actor_optimizer,
            value_head_optimizer=self.value_head_optimizer,
            opd_config=self.opd_config,
        )

    def _create_rollout(self):
        return RobOPDRollout(
            module=self.actor_module_fsdp,
            config=self.config.rollout,
            teacher_config=self.teacher_config,
            opd_config=self.opd_config,
        )

    def _validate_rollout_for_update(self, output):
        super()._validate_rollout_for_update(output)
        self.actor.publish_sampled_snapshot(output)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_log_prob(self, data: DataProto):
        assert self._is_actor
        data = data.to('cuda')
        top_k = int(self.opd_config.top_k)
        response_action_idx = data.batch['responses'] - self.actor.action_0_id

        if self._is_offload_param:
            load_fsdp_param_and_grad(
                module=self.actor_module_fsdp,
                device_id=torch.cuda.current_device(),
                load_grad=self._is_offload_grad,
            )

        data.meta_info.update({
            'micro_batch_size': self.config.rollout.log_prob_micro_batch_size,
            'temperature': self.config.rollout.temperature,
            'use_dynamic_bsz': self.config.rollout.log_prob_use_dynamic_bsz,
            'max_token_len': self.config.rollout.log_prob_max_token_len_per_gpu,
            'pad_token_id': self.tokenizer.pad_token_id,
            'top_k': top_k,
            'need_per_token': True,
        })
        result = self.actor.compute_log_prob(data=data)
        tensors = {
            'response_action_idx': response_action_idx,
            OPD_STUDENT_SAMPLED_LOG_PROBS: result['old_per_token_log_probs'],
        }
        if top_k > 0:
            tensors['student_top_k_action_ids'] = result['student_top_k_action_ids']
            tensors['student_top_k_log_probs'] = result['student_top_k_log_probs']
        output = DataProto.from_dict(tensors=tensors).to('cpu')

        if self._is_offload_param:
            offload_fsdp_param_and_grad(
                module=self.actor_module_fsdp, offload_grad=self._is_offload_grad
            )
        torch.cuda.synchronize()
        torch.distributed.barrier()
        torch.cuda.empty_cache()
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_distillation_reward(self, data: DataProto):
        assert self._is_actor
        data = data.to('cuda')
        if self._is_offload_param:
            load_fsdp_param_and_grad(
                module=self.actor_module_fsdp,
                device_id=torch.cuda.current_device(),
                load_grad=self._is_offload_grad,
            )
        data.meta_info.update({
            'micro_batch_size': self.config.rollout.log_prob_micro_batch_size,
            'temperature': self.config.rollout.temperature,
            'use_dynamic_bsz': self.config.rollout.log_prob_use_dynamic_bsz,
            'max_token_len': self.config.rollout.log_prob_max_token_len_per_gpu,
            'top_k': int(self.opd_config.top_k),
        })
        output = DataProto.from_dict(
            tensors=self.actor.compute_distillation_reward(data=data)
        ).to('cpu')
        if self._is_offload_param:
            offload_fsdp_param_and_grad(
                module=self.actor_module_fsdp, offload_grad=self._is_offload_grad
            )
        torch.cuda.synchronize()
        torch.distributed.barrier()
        torch.cuda.empty_cache()
        return output


class FlowOPDActorRolloutWorker(OPDStudentWorkerMixin, FlowActorRolloutRefWorker):
    """Flow student worker with policy-only optimization and Gaussian snapshots."""

    def _uses_value_optimizer(self):
        """Pure distillation never creates critic optimizer state."""
        return False

    def _create_actor(self):
        """Bind the Flow policy-only update adapter."""
        return FlowDataParallelOPDActor(
            config=self.config.actor, processor=self.processor,
            actor_module=self.actor_module_fsdp, actor_optimizer=self.actor_optimizer,
            opd_config=self.opd_config,
        )

    def _create_rollout(self):
        """Keep teacher observations alongside sampled Flow transitions."""
        return FlowOPDRollout(
            module=self.actor_module_fsdp, config=self.config.rollout,
            teacher_config=self.teacher_config, opd_config=self.opd_config,
        )

    def _validate_rollout_for_update(self, output):
        super()._validate_rollout_for_update(output)
        required = ('old_per_token_log_probs', 'flow_transition_mean', 'flow_transition_std')
        missing = [key for key in required if key not in output.batch]
        if missing:
            raise KeyError(f"Flow OPD rollout is missing snapshot fields: {missing}")
        output.batch[OPD_STUDENT_SAMPLED_LOG_PROBS] = output.batch['old_per_token_log_probs'].detach()
        output.batch[OPD_TRANSITION_MEAN] = output.batch['flow_transition_mean'].detach()
        output.batch[OPD_TRANSITION_STD] = output.batch['flow_transition_std'].detach()
        if 'flow_second_log_probs' in output.batch.keys():
            output.batch[OPD_SECOND_STUDENT_LOG_PROBS] = output.batch['flow_second_log_probs'].detach()
            output.batch[OPD_SECOND_TRANSITION_MEAN] = output.batch['flow_second_transition_mean'].detach()
            output.batch[OPD_SECOND_TRANSITION_STD] = output.batch['flow_second_transition_std'].detach()


class RobOPDTeacherWorker(Worker):
    """Frozen teacher with parallel OFT categorical and Flow Gaussian scorers."""

    def __init__(self, config, opd_config, policy_config):
        super().__init__()
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend='nccl')

        self.config = config
        self.opd_config = opd_config
        self.policy_config = policy_config
        self.is_flow = policy_config.model.action_mode == 'flow'
        world_size = torch.distributed.get_world_size()
        self.micro_batch_size = int(config.micro_batch_size) // world_size
        if self.micro_batch_size <= 0:
            raise ValueError(
                'teacher.micro_batch_size must be at least the teacher world size.'
            )

        from torch.distributed.device_mesh import init_device_mesh
        self.device_mesh = init_device_mesh(
            'cuda', mesh_shape=(world_size,), mesh_dim_names=['fsdp']
        )
        self._is_offload_param = config.model.fsdp_config.get('param_offload', False)
        self._is_offload_grad = config.model.fsdp_config.get('grad_offload', False)
        self.action_token_len = int(policy_config.model.action_token_len)
        self.action_chunks_len = int(policy_config.model.action_chunks_len)
        self.attn_mode = policy_config.actor.get('attn_mode', 'separate')
        self.value_choice = policy_config.actor.get('value_choice', 'prompt_last')
        self.teacher_temperature = float(opd_config.teacher_temperature)
        self.top_k = int(opd_config.top_k)
        self.opd_mode = core_algos.resolve_opd_mode(
            self.top_k, policy_config.model.action_mode,
        )

    def _extra_teacher_select_keys(self):
        """Hook: extra batch keys the OFT scorer needs (none for standalone OPD)."""
        return []

    def _extra_teacher_outputs(self, micro_batch, log_probs, values, batch_size, trajectory_length):
        """Hook: extra per-decision outputs from the same OFT teacher forward.

        log_probs are the teacher's full action-bin log-probs [B*T, A, 256] and values
        its value-head output [B*T]. Standalone OPD returns nothing extra.
        """
        return {}

    def _build_model(self):
        from torch.distributed.fsdp import (
            FullyShardedDataParallel as FSDP,
            MixedPrecision,
            ShardingStrategy,
        )

        model_path = self.config.model.path
        kwargs = {'attn_implementation': 'sdpa'} if self.is_flow else {}
        teacher_module = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, dtype=torch.bfloat16, local_files_only=True, **kwargs
        )
        self.processor = AutoProcessor.from_pretrained(
            model_path, local_files_only=True
        )
        action_token_ids = [] if self.is_flow else validate_action_token_range(
            self.processor.tokenizer,
            embedding_rows=get_model_embedding_rows(teacher_module),
            context='Teacher OFT checkpoint',
        )

        self.tokenizer = self.processor.tokenizer
        self.action_0_id = action_token_ids[0] if action_token_ids else None
        torch.distributed.barrier()

        if self.is_flow:
            from verl.utils.vla_utils.flow_matching import FlowRuntimeConfig
            from verl.utils.vla_utils.qwen_flow import attach_qwen_flow_action_head

            # Teacher architecture is checkpoint-owned; time grid and covariance
            # are student-runtime-owned so both score the same probability event.
            self.flow_runtime = FlowRuntimeConfig.from_config(self.policy_config.model)
            attach_qwen_flow_action_head(
                teacher_module, model_path, self.flow_runtime,
                expected_horizon=self.action_chunks_len, expected_action_dim=self.action_token_len,
            )
            auto_wrap_policy = get_flow_fsdp_wrap_policy(
                teacher_module, self.config.model.fsdp_config.get('wrap_policy'),
            )
        else:
            auto_wrap_policy = get_fsdp_wrap_policy_vlm(
                module=teacher_module,
                config=self.config.model.fsdp_config.get('wrap_policy', None),
                is_lora=False,
            )
        teacher_module.requires_grad_(False)
        teacher_module.eval()
        sharding_strategy = (
            ShardingStrategy.SHARD_GRAD_OP
            if auto_wrap_policy is None
            else ShardingStrategy.FULL_SHARD
        )
        mixed_precision = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
            cast_root_forward_inputs=not self.is_flow,
        )
        return FSDP(
            teacher_module,
            param_init_fn=init_fn,
            use_orig_params=True,
            auto_wrap_policy=auto_wrap_policy,
            device_id=torch.cuda.current_device(),
            sharding_strategy=sharding_strategy,
            mixed_precision=mixed_precision,
            sync_module_states=True,
            device_mesh=self.device_mesh,
        )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        import_external_libs(self.config.model.get('external_lib', None))
        self.teacher_module_fsdp = self._build_model()
        if self._is_offload_param:
            offload_fsdp_param_and_grad(
                module=self.teacher_module_fsdp,
                offload_grad=self._is_offload_grad,
            )
        torch.cuda.synchronize()
        torch.distributed.barrier()
        torch.cuda.empty_cache()

    def _teacher_action_log_probs(self, micro_batch):
        batch_size = micro_batch['teacher_input_ids'].size(0)
        trajectory_length = micro_batch['teacher_input_ids'].size(1)
        action_length = self.action_token_len * self.action_chunks_len
        input_ids = micro_batch['teacher_input_ids'].reshape(
            (batch_size * trajectory_length,) + micro_batch['teacher_input_ids'].shape[2:]
        )
        attention_mask = micro_batch['teacher_attention_mask'].reshape(
            (batch_size * trajectory_length,) + micro_batch['teacher_attention_mask'].shape[2:]
        )
        pixel_values = micro_batch['teacher_pixel_values'].reshape(
            (batch_size * trajectory_length,) + micro_batch['teacher_pixel_values'].shape[2:]
        )
        image_grid_thw = micro_batch['teacher_image_grid_thw'].reshape(
            (batch_size * trajectory_length,)
            + micro_batch['teacher_image_grid_thw'].shape[2:]
        )

        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            action_logits, values = self.teacher_module_fsdp(
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask,
                action_length=action_length,
                attn_mode=self.attn_mode,
                value_choice=self.value_choice,
            )
        logits = extract_action_bins(action_logits, self.action_0_id)
        scaled_logits = logits / self.teacher_temperature
        # Both objectives accumulate teacher log-probabilities across a support or a
        # 56-token group, so normalize in float32 even though the model forward
        # itself remains under bf16 autocast.
        log_probs = torch.log_softmax(scaled_logits, dim=-1, dtype=torch.float32)
        return log_probs, batch_size, trajectory_length, action_length, values

    def _forward_micro_batch(self, micro_batch):
        if self.is_flow:
            return self._forward_flow_micro_batch(micro_batch)
        log_probs, batch_size, trajectory_length, action_length, values = (
            self._teacher_action_log_probs(micro_batch)
        )
        extra_outputs = self._extra_teacher_outputs(
            micro_batch, log_probs, values, batch_size, trajectory_length,
        )

        response_indices = micro_batch['response_action_idx'].reshape(
            batch_size * trajectory_length, action_length, 1
        ).long()
        teacher_sampled_log_probs = torch.gather(
            log_probs, 2, response_indices
        ).squeeze(-1).reshape(batch_size, trajectory_length, action_length)
        if self.opd_mode.endswith('_sample'):
            # Per-token teacher/old gap on the executed action bins.
            return {
                'rm_scores': teacher_sampled_log_probs
                - micro_batch[OPD_STUDENT_SAMPLED_LOG_PROBS].float(),
                OPD_TEACHER_SAMPLED_LOG_PROBS: teacher_sampled_log_probs,
                **extra_outputs,
            }

        student_ids = micro_batch['student_top_k_action_ids']
        candidate_count = student_ids.size(-1)
        student_ids = student_ids.reshape(
            batch_size * trajectory_length, action_length, candidate_count
        ).long()
        teacher_on_student = torch.gather(log_probs, 2, student_ids)
        teacher_top_log_probs, teacher_top_ids = torch.topk(
            log_probs, k=self.top_k, dim=-1
        )
        matches = student_ids.unsqueeze(-1) == teacher_top_ids.unsqueeze(-2)

        def reshape_candidates(tensor):
            return tensor.reshape(
                batch_size, trajectory_length, action_length, tensor.size(-1)
            )

        return {
            'teacher_on_student_log_probs': reshape_candidates(teacher_on_student),
            'teacher_top_k_action_ids': reshape_candidates(teacher_top_ids),
            'teacher_top_k_log_probs': reshape_candidates(teacher_top_log_probs),
            'overlap_mask': reshape_candidates(matches.any(dim=-1).float()),
            'teacher_in_student_mask': reshape_candidates(
                matches.any(dim=-2).float()
            ),
            OPD_TEACHER_SAMPLED_LOG_PROBS: teacher_sampled_log_probs,
            **extra_outputs,
        }

    @torch.no_grad()
    def _forward_flow_micro_batch(self, micro_batch):
        """Score student transitions with the teacher's own vision prefix."""
        from verl.utils.vla_utils.qwen_flow import replay_qwen_flow_policy
        from verl.workers.actor.dp_rob import _flow_chunk_ranges

        batch_size, steps = micro_batch['teacher_input_ids'].shape[:2]
        inputs = {name: micro_batch['teacher_' + name].flatten(0, 1)
                  for name in ('input_ids', 'attention_mask', 'pixel_values', 'image_grid_thw')}
        inputs.update({name: micro_batch[name].flatten(0, 1)
                       for name in ('flow_x_t', 'flow_x_next')})
        inputs['denoise_index'] = micro_batch['flow_denoise_index'].flatten(0, 1)
        two_steps = 'flow_second_x_t' in micro_batch.keys()
        if two_steps:
            inputs.update({name: micro_batch[name].flatten(0, 1)
                           for name in ('flow_second_x_t', 'flow_second_x_next')})
            inputs['second_denoise_index'] = micro_batch['flow_second_denoise_index'].flatten(0, 1)
        logps, means, second_logps, second_means = [], [], [], []
        chunk_size = int(self.policy_config.actor.traj_mini_batch_size)
        for start, end in _flow_chunk_ranges(batch_size * steps, chunk_size):
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                outputs = replay_qwen_flow_policy(
                    self.teacher_module_fsdp,
                    **{key: value[start:end] for key, value in inputs.items()},
                    runtime_config=self.flow_runtime,
                    compute_values=False, return_transition=True,
                    attn_mode=self.attn_mode, value_choice=self.value_choice,
                )
            logp, _, _, transition = outputs[:4]
            std = micro_batch[OPD_TRANSITION_STD].flatten(0, 1)[start:end]
            if not torch.equal(std, transition.std):
                raise ValueError('Flow teacher/student transition covariances must match.')
            logps.append(logp)
            means.append(transition.mean)
            if two_steps:
                second_logp, second_transition = outputs[4]
                second_std = micro_batch[OPD_SECOND_TRANSITION_STD].flatten(0, 1)[start:end]
                if not torch.equal(second_std, second_transition.std):
                    raise ValueError('Flow teacher/student transition covariances must match.')
                second_logps.append(second_logp)
                second_means.append(second_transition.mean)
        teacher_logp = torch.cat(logps).reshape(batch_size, steps, -1)
        teacher_mean = torch.cat(means)
        result = {
            OPD_TEACHER_SAMPLED_LOG_PROBS: teacher_logp,
            'rm_scores': teacher_logp - micro_batch[OPD_STUDENT_SAMPLED_LOG_PROBS].float(),
            # Diagnostics only: the per-coordinate KL of opd/flow_* metrics.
            OPD_TEACHER_TRANSITION_MEAN: teacher_mean.reshape(batch_size, steps, *teacher_mean.shape[1:]),
        }
        if two_steps:
            second_mean = torch.cat(second_means)
            result[OPD_SECOND_RM_SCORES] = (
                torch.cat(second_logps).reshape(batch_size, steps, -1)
                - micro_batch[OPD_SECOND_STUDENT_LOG_PROBS].float()
            )
            result[OPD_SECOND_TEACHER_TRANSITION_MEAN] = second_mean.reshape(
                batch_size, steps, *second_mean.shape[1:]
            )
        return result

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_teacher_score(self, data: DataProto):
        data = data.to('cuda')
        if self._is_offload_param:
            load_fsdp_param_and_grad(
                module=self.teacher_module_fsdp,
                device_id=torch.cuda.current_device(),
                load_grad=self._is_offload_grad,
            )
        select_keys = [
            'teacher_input_ids',
            'teacher_attention_mask',
            'teacher_pixel_values',
            'teacher_image_grid_thw',
            'finish_step',
        ]
        if self.is_flow:
            select_keys += ['flow_x_t', 'flow_x_next', 'flow_denoise_index',
                            OPD_TRANSITION_STD, OPD_STUDENT_SAMPLED_LOG_PROBS]
            if 'flow_second_x_t' in data.batch.keys():
                select_keys += ['flow_second_x_t', 'flow_second_x_next', 'flow_second_denoise_index',
                                OPD_SECOND_TRANSITION_STD, OPD_SECOND_STUDENT_LOG_PROBS]
        else:
            select_keys.append('response_action_idx')
            if self.opd_mode.endswith('_sample'):
                select_keys.append(OPD_STUDENT_SAMPLED_LOG_PROBS)
            else:
                select_keys.append('student_top_k_action_ids')
            select_keys.extend(self._extra_teacher_select_keys())
        batch = data.select(batch_keys=select_keys).batch

        outputs = defaultdict(list)
        for micro_batch in batch.split(self.micro_batch_size):
            result = self._forward_micro_batch(micro_batch.cuda())
            for key, value in result.items():
                outputs[key].append(value)
        output = DataProto.from_dict(
            tensors={key: torch.concat(value, dim=0) for key, value in outputs.items()}
        ).to('cpu')
        if self._is_offload_param:
            offload_fsdp_param_and_grad(
                module=self.teacher_module_fsdp,
                offload_grad=self._is_offload_grad,
            )
        torch.cuda.synchronize()
        torch.distributed.barrier()
        torch.cuda.empty_cache()
        return output
