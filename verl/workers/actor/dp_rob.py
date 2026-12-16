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
Single Process Actor
"""
import contextlib
import math
import torch.nn.functional as F
import itertools
from typing import Tuple

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.workers.actor.base import BasePPOActor
from verl.utils.py_functional import append_to_dict
from verl.utils.fsdp_utils import clip_grad_norm_mixed_
from verl.utils.vla_utils.flow_matching import FlowRuntimeConfig
from verl.utils.seqlen_balancing import rearrange_micro_batches, get_reverse_idx
import verl.utils.torch_functional as verl_F
from verl.utils.vla_utils import (
    is_flow_action_mode,
    validate_vla_action_mode,
)
# from flash_attn.bert_padding import pad_input, unpad_input, rearrange, index_first_axis

__all__ = ['RobDataParallelPPOActor', 'FlowPPOActor']


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in ("1", "true", "yes", "y", "on")
    return bool(value)


class RobDataParallelPPOActor(BasePPOActor):

    # Existing OPD subclasses use this capability flag during construction.
    is_flow = False
    # Rollout and replay must normalize the sampled-action likelihood in the
    # same dtype, or the PPO ratio drifts before any parameter update.  PPO
    # keeps bf16 like the model logits; OPD subclasses override with float32.
    action_logprob_dtype = torch.bfloat16

    def __init__(
        self,
        config,
        processor,
        actor_module: nn.Module,
        actor_optimizer: torch.optim.Optimizer = None,
        value_head_optimizer: torch.optim.Optimizer = None,
    ):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.processor = processor
        action_mode = self.config.get("action_mode", "oft")
        validate_vla_action_mode(self.config.get("vla", None), action_mode)
        if action_mode != "oft":
            raise ValueError("RobDataParallelPPOActor only supports OFT actions.")
        self.action_0_id = self.processor.tokenizer.vocab.get("<action_0>")
        print(f"action_0_id: {self.action_0_id}")
        self.actor_optimizer = actor_optimizer
        self.value_head_optimizer = value_head_optimizer
        self.use_remove_padding = self.config.get('use_remove_padding', False)
        print(f'Actor use_remove_padding={self.use_remove_padding}')
        print(f'PRM use dynamic bsz={self.config.get("use_dynamic_bsz", False)}')
        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = False #self.ulysses_sequence_parallel_size > 1
        self.compute_entropy_from_logits = torch.compile(verl_F.entropy_from_logits, dynamic=True)

    def process_tensor(self, tensor, pad_id):
        mask = tensor != pad_id
        if not torch.all(mask == mask[0:1], dim=1).all():
            raise ValueError("Padding error!")
        base_mask = mask[0]
        valid_len = base_mask.sum().item()
        return tensor[:, base_mask], valid_len
    
    def generate_traj_mask(self, end_step, traj_len):
        """
        Args:
            end_step: (batch_size,), 
            traj_len: 
        Returns:
            mask: (batch_size, traj_len),
        """
        steps = torch.arange(traj_len, device=end_step.device)  # (traj_len,)
        steps_expanded = steps.unsqueeze(0).expand(end_step.size(0), -1)
        mask = steps_expanded < end_step.unsqueeze(1)  # (batch_size, traj_len)
        return mask
    
    def apply_mask_with_grad_control(self, log_probs, entropy, mask):
        """
        Args:
            log_probs: (batch_size, traj_len, ...)
            entropy:   (batch_size, traj_len, ...)
            mask:      (batch_size, traj_len)
        Returns:
            log_probs_masked: 
            entropy_masked:   
        """
        mask_expanded = mask.unsqueeze(-1)  

        log_probs_masked = torch.where(
            mask_expanded,
            log_probs,
            torch.zeros_like(log_probs, requires_grad=False)  
        )

        entropy_masked = torch.where(
            mask_expanded,
            entropy,
            torch.zeros_like(entropy, requires_grad=False)   
        )

        return log_probs_masked, entropy_masked

    def _forward_micro_batch(self, micro_batch, temperature, top_k=0, target_action_ids=None) -> dict:
        """
        micro_batch:

        Returns a dict with (B = batch_size, T = traj_len, A = action_token_len*action_chunks_len = 56):
            entropy:              # (B, T)              per-step entropy (sum over A action tokens)
            log_probs:            # (B, T)              per-step log-prob (sum over A action tokens)
            per_token_log_probs:  # (B, T, A)           per-action-token log-prob of the sampled token
            topk_action_ids:      # (B, T, A, top_k)    ACTION INDEX (0..255) of student top-k (only if top_k>0 and target_action_ids is None)
            topk_log_probs:       # (B, T, A, top_k)    student log-prob of its own top-k (only if top_k>0 and target_action_ids is None)
            target_log_probs:     # (B, T, A, K)        student log-prob gathered at provided target_action_ids (only if target_action_ids is not None)

        Candidate probabilities are computed on the 256-token action subspace and indexed by
        ACTION INDEX (token_id - action_0_id) so they are tokenizer-agnostic across model families.
        """
        
        batch_size = micro_batch['responses'].size(0)
        traj_len = micro_batch['responses'].size(1)
        tot_pad_len = micro_batch['input_ids'].size(2)
        
        assert all(micro_batch[key].size(0) == batch_size for key in ['responses', 'input_ids', 'attention_mask', 'pixel_values'])
        assert all(micro_batch[key].size(1) == traj_len for key in ['responses', 'input_ids', 'attention_mask', 'pixel_values'])
        assert all(micro_batch[key].size(2) == tot_pad_len for key in [ 'input_ids', 'attention_mask'])

        response_length = micro_batch['responses'].size(-1) # 7*8
        
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            input_ids = micro_batch['input_ids']
            attention_mask = micro_batch['attention_mask']
            pixel_values = micro_batch["pixel_values"]
            responses = micro_batch["responses"]
            image_grid_thw = micro_batch["image_grid_thw"] if "image_grid_thw" in micro_batch.keys() else None
            
            input_ids = input_ids.reshape((batch_size * traj_len,) + input_ids.shape[2:])
            attention_mask = attention_mask.reshape((batch_size * traj_len,) + attention_mask.shape[2:])
            pixel_values = pixel_values.reshape((batch_size * traj_len,) + pixel_values.shape[2:])
            responses = responses.reshape((batch_size * traj_len,) + responses.shape[2:])
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.reshape((batch_size * traj_len,) + image_grid_thw.shape[2:])

            if self.config.vla == "qwen-oft":
                all_action_tokens_len = self.config.action_token_len * self.config.action_chunks_len
                if response_length != all_action_tokens_len:
                    raise ValueError(
                        f"response length mismatch: got {response_length}, expected {all_action_tokens_len}."
                    )
                action_logits, _ = self.actor_module(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    attention_mask=attention_mask,
                    action_length=all_action_tokens_len,
                    image_grid_thw=image_grid_thw,
                    attn_mode=self.config.attn_mode,
                    value_choice=self.config.value_choice,
                )
                action_logits_last256 = action_logits[..., self.action_0_id:self.action_0_id + 256]
                scaled_logits = action_logits_last256 / temperature
                logprobs_tensor = F.log_softmax(
                    scaled_logits, dim=-1, dtype=self.action_logprob_dtype
                )
                idxes = responses.unsqueeze(-1) - self.action_0_id      # (B*T, A, 1) action index 0..255
                per_token_log_probs = torch.gather(logprobs_tensor, 2, idxes).squeeze(-1).float()  # (B*T, A)
                entropy_pt = verl_F.entropy_from_logits(scaled_logits)  # (B*T, A)

                action_len = per_token_log_probs.size(1)
                log_probs = per_token_log_probs.sum(dim=1).reshape(batch_size, traj_len)
                entropy = entropy_pt.sum(dim=1).reshape(batch_size, traj_len)

                result = {
                    'entropy': entropy,
                    'log_probs': log_probs,
                    'per_token_log_probs': per_token_log_probs.reshape(batch_size, traj_len, action_len),
                }

                if target_action_ids is not None:
                    # Gather log-prob at the provided candidate action indices. (B*T, A, K)
                    k = target_action_ids.size(-1)
                    tgt = target_action_ids.reshape(batch_size * traj_len, action_len, k).long()
                    target_log_probs = torch.gather(logprobs_tensor, 2, tgt)
                    result['target_log_probs'] = target_log_probs.reshape(batch_size, traj_len, action_len, k)
                elif top_k > 0:
                    topk_log_probs, topk_action_ids = torch.topk(logprobs_tensor, k=top_k, dim=-1)  # (B*T, A, top_k)
                    result['topk_log_probs'] = topk_log_probs.reshape(batch_size, traj_len, action_len, top_k)
                    result['topk_action_ids'] = topk_action_ids.reshape(batch_size, traj_len, action_len, top_k)

            else:
                raise ValueError(f"Unknown VLA type: {self.config.vla}")

            return result
        
    def _forward_micro_batch_update(self, input_ids, attention_mask, pixel_values, responses, temperature, image_grid_thw, target_action_ids=None, target_temperature=None) -> Tuple[torch.Tensor, ...]:
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            all_action_tokens_len = self.config.action_token_len*self.config.action_chunks_len
            action_logits, v_preds = self.actor_module(
                input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                action_length=all_action_tokens_len,
                image_grid_thw=image_grid_thw,
                attn_mode=self.config.attn_mode,
                value_choice=self.config.value_choice,
            )
            # Training likelihoods must keep their gradient path.
            if torch.is_grad_enabled():
                assert action_logits.requires_grad
        
        action_logits_last256 = action_logits[..., self.action_0_id:self.action_0_id+256]
        scaled_logits = action_logits_last256 / temperature
        logprobs_tensor = F.log_softmax(
            scaled_logits, dim=-1, dtype=self.action_logprob_dtype
        )
        idxes = responses.unsqueeze(-1) - self.action_0_id
        per_token_logprobs = torch.gather(logprobs_tensor, 2, idxes).squeeze(-1).float()

        # Differentiable student log-probs at the provided candidate ACTION indices.
        # candidate_logprobs: (1, n, A, K)
        candidate_logprobs = None
        if target_action_ids is not None:
            candidate_logprobs_tensor = logprobs_tensor
            if target_temperature is not None and float(target_temperature) != float(temperature):
                candidate_logprobs_tensor = F.log_softmax(
                    action_logits_last256 / target_temperature, dim=-1,
                    dtype=self.action_logprob_dtype,
                )
            n_pos, action_len = per_token_logprobs.shape[0], per_token_logprobs.shape[1]
            k = target_action_ids.size(-1)
            tgt = target_action_ids.reshape(n_pos, action_len, k).long()
            candidate_logprobs = torch.gather(candidate_logprobs_tensor, 2, tgt)  # (n, A, K)
            candidate_logprobs = candidate_logprobs.unsqueeze(0)  # (1, n, A, K)

        per_token_logprobs = per_token_logprobs.unsqueeze(0)
        logprobs = per_token_logprobs.sum(dim=-1)

        v_preds = v_preds.reshape((1, -1))

        # PPO aggregates the per-token tensor at its configured ratio level.
        return logprobs, v_preds, candidate_logprobs, per_token_logprobs


    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
            
        self.actor_optimizer.step()
        self.value_head_optimizer.step()
        return grad_norm


    def compute_log_prob(self, data: DataProto) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        
        self.actor_module.eval()

        micro_batch_size = data.meta_info['micro_batch_size'] #256
        temperature = data.meta_info['temperature']  # temperature must be in the data.meta_info to avoid slient error # 1
        use_dynamic_bsz = data.meta_info['use_dynamic_bsz'] #trues
        self.pad_token_id = data.meta_info.get('pad_token_id', self.processor.tokenizer.pad_token_id)
        
        select_keys = ['responses', 'input_ids', 'attention_mask', 'pixel_values', "finish_step"]
        if "image_grid_thw" in data.batch.keys():
            select_keys.append("image_grid_thw")

        batch = data.select(batch_keys=select_keys).batch

        if use_dynamic_bsz:
            # split using dynamic bsz
            max_token_len = data.meta_info['max_token_len'] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            micro_batches = batch.split(micro_batch_size)

        top_k = data.meta_info.get('top_k', 0)
        # Candidate scoring needs per-action-token log-probs ([B,T,A]); the reference-policy
        # caller expects a bare [B,T] tensor. Return a dict only when explicitly requested.
        need_per_token = bool(data.meta_info.get('need_per_token', False)) or top_k > 0

        log_probs_lst = []
        per_token_lst = []
        topk_ids_lst = []
        topk_lp_lst = []
        for micro_batch in micro_batches:
            with torch.no_grad():
                out = self._forward_micro_batch(micro_batch, temperature=temperature, top_k=top_k)
            log_probs_lst.append(out['log_probs'])
            if need_per_token:
                per_token_lst.append(out['per_token_log_probs'])
            if top_k > 0:
                topk_ids_lst.append(out['topk_action_ids'])
                topk_lp_lst.append(out['topk_log_probs'])
        log_probs = torch.concat(log_probs_lst, dim=0)
        if need_per_token:
            per_token_log_probs = torch.concat(per_token_lst, dim=0)
        if top_k > 0:
            student_top_k_action_ids = torch.concat(topk_ids_lst, dim=0)
            student_top_k_log_probs = torch.concat(topk_lp_lst, dim=0)

        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]
            if need_per_token:
                per_token_log_probs = per_token_log_probs[revert_indices]
            if top_k > 0:
                student_top_k_action_ids = student_top_k_action_ids[revert_indices]
                student_top_k_log_probs = student_top_k_log_probs[revert_indices]

        if need_per_token:
            result = {
                'old_log_probs': log_probs,
                'old_per_token_log_probs': per_token_log_probs,
            }
            if top_k > 0:
                result['student_top_k_action_ids'] = student_top_k_action_ids
                result['student_top_k_log_probs'] = student_top_k_log_probs
            return result
        return log_probs



    def update_policy(self, data: DataProto):

        self.actor_module.train()

        assert self.config.ppo_mini_batch_size % self.config.ppo_micro_batch_size == 0
        self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size
        temperature = data.meta_info['temperature']  # temperature must be in the data.meta_info to avoid slient error

        select_keys = ['responses', 'input_ids', 'attention_mask', 'pixel_values', 'old_log_probs', 'old_per_token_log_probs', 'advantages', "finish_step", "image_grid_thw", "old_values", "returns"]

        batch = data.select(batch_keys=select_keys).batch
        assert self.config.ppo_micro_batch_size == 1

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        dataloader = batch.split(self.config.ppo_mini_batch_size)
        metrics = {}
        for batch_idx, data in enumerate(dataloader):

            # split batch into micro_batches
            mini_batch = data
            if self.config.use_dynamic_bsz:
                max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
            else:
                # split batch into micro_batches
                micro_batches = mini_batch.split(self.config.ppo_micro_batch_size)

            self.actor_optimizer.zero_grad()
            self.value_head_optimizer.zero_grad()

            for test_idx, data in enumerate(micro_batches):
                data = data.cuda()  # actor device is cpu when using offload
                responses = data['responses']
                old_values = data['old_values']

                response_length = responses.size(1)
                finish_step = torch.ceil(data['finish_step'] / self.config.action_chunks_len).long()
                steps = torch.arange(response_length, device=data['responses'].device)  # (traj_len,)
                steps_expanded = steps.unsqueeze(0).expand(data['responses'].size(0), -1)
                response_mask = steps_expanded < finish_step.unsqueeze(1)  # (batch_size, traj_len)

                response_mask_sum = response_mask.sum(axis=None).clamp_min(1)

                old_log_prob = data['old_log_probs']
                old_per_token_log_prob = data['old_per_token_log_probs']
                core_algos.check_joint_action_log_probs(old_log_prob, old_per_token_log_prob)
                advantages = data['advantages']
                returns = data['returns']


                #clip_ratio = self.config.clip_ratio
                clip_ratio_high = self.config.clip_ratio_high
                clip_ratio_low = self.config.clip_ratio_low
                entropy_coeff = self.config.entropy_coeff

                batch_size = data['responses'].size(0)
                traj_len = data['responses'].size(1)
                tot_pad_len = data['input_ids'].size(2)
                
                
                input_ids = data['input_ids']
                attention_mask = data['attention_mask']
                pixel_values = data["pixel_values"]
                image_grid_thw = data["image_grid_thw"]
                

                input_ids = input_ids.reshape((batch_size * traj_len,) + input_ids.shape[2:])
                attention_mask = attention_mask.reshape((batch_size * traj_len,) + attention_mask.shape[2:])
                pixel_values = pixel_values.reshape((batch_size * traj_len,) + pixel_values.shape[2:])
                image_grid_thw = image_grid_thw.reshape((batch_size * traj_len,) + image_grid_thw.shape[2:])
                responses = responses.reshape((batch_size * traj_len,) + responses.shape[2:])

                loss_info = {
                    'actor/value_loss':0,
                    'actor/value_clipfrac': 0,
                    'actor/action_pg_loss':0,
                    'actor/action_pg_clipfrac': 0,
                    'actor/action_ppo_kl': 0,
                    'actor/loss': 0,
                }
                
                chunk_size = int(self.config.traj_mini_batch_size)
                assert traj_len % chunk_size == 0

                for i in range(0, traj_len, chunk_size):
                    slice_id = i
                    next_slice_id = i + chunk_size

                    is_last_backward = (
                        test_idx == len(micro_batches) - 1 and next_slice_id == traj_len
                    )
                    defer_sync = self.config.get('accumulation_no_sync', False) and not is_last_backward
                    sync_context = self.actor_module.no_sync() if defer_sync else contextlib.nullcontext()
                    sync_context.__enter__()

                    log_prob, v_preds, candidate_logprobs, per_token_log_prob = self._forward_micro_batch_update(input_ids=input_ids[slice_id:next_slice_id],
                                                                         attention_mask=attention_mask[slice_id:next_slice_id], 
                                                                         pixel_values=pixel_values[slice_id:next_slice_id], 
                                                                         responses=responses[slice_id:next_slice_id], 
                                                                         temperature=temperature,
                                                                         image_grid_thw=image_grid_thw[slice_id:next_slice_id],
                                                                         target_action_ids=None)

                    old_log_prob_tmp = old_log_prob[:, slice_id: next_slice_id]
                    old_per_token_log_prob_tmp = old_per_token_log_prob[:, slice_id: next_slice_id]
                    advantages_tmp = advantages[:, slice_id: next_slice_id]
                    returns_tmp = returns[:, slice_id: next_slice_id]
                    response_mask_tmp = response_mask[:, slice_id: next_slice_id]
                    old_values_tmp = old_values[:, slice_id: next_slice_id]
                    response_mask_tmp_sum = response_mask_tmp.sum(axis=None)

                    # One PPO ratio per action: the sum of its D token log-probs.
                    selected_old_log_prob = core_algos.aggregate_action_log_probs(
                        old_per_token_log_prob_tmp,
                        int(self.config.action_chunks_len),
                        int(self.config.action_token_len),
                    )
                    selected_log_prob = core_algos.aggregate_action_log_probs(
                        per_token_log_prob,
                        int(self.config.action_chunks_len),
                        int(self.config.action_token_len),
                    )
                    if not torch.isfinite(selected_old_log_prob).all() or not torch.isfinite(selected_log_prob).all():
                        raise FloatingPointError("Non-finite action log-prob in the PPO ratio.")
                    action_advantages_tmp = core_algos.expand_decision_tensor(
                        advantages_tmp.float(), selected_log_prob
                    )
                    action_response_mask_tmp = core_algos.expand_decision_tensor(
                        response_mask_tmp, selected_log_prob
                    )

                    action_pg_loss, action_pg_clipfrac, action_ppo_kl = core_algos.compute_policy_loss(old_log_prob=selected_old_log_prob,
                                                                            log_prob=selected_log_prob,
                                                                            advantages=action_advantages_tmp,
                                                                            eos_mask=action_response_mask_tmp,
                                                                            clip_ratio_high=clip_ratio_high,
                                                                            clip_ratio_low=clip_ratio_low)

                    value_loss, value_clipfrac = core_algos.compute_value_loss(vpreds=v_preds,
                                                                            returns=returns_tmp,
                                                                            values=old_values_tmp,
                                                                            eos_mask=response_mask_tmp,
                                                                            high_clip_ratio=clip_ratio_high,
                                                                            low_clip_ratio=clip_ratio_low)


                    value_loss = value_loss * response_mask_tmp_sum / response_mask_sum
                    value_clipfrac = value_clipfrac * response_mask_tmp_sum / response_mask_sum

                    action_pg_loss = action_pg_loss* response_mask_tmp_sum / response_mask_sum
                    action_pg_clipfrac = action_pg_clipfrac* response_mask_tmp_sum / response_mask_sum
                    action_ppo_kl = action_ppo_kl* response_mask_tmp_sum / response_mask_sum

                    loss = (action_pg_loss + value_loss) / self.gradient_accumulation
                    loss.backward()
                    
                    loss_info['actor/loss'] =  loss_info['actor/loss'] + (action_pg_loss + value_loss).detach().item()
                    loss_info['actor/value_loss'] =  loss_info['actor/value_loss'] + value_loss.detach().item()
                    loss_info['actor/value_clipfrac'] =  loss_info['actor/value_clipfrac'] + value_clipfrac.detach().item()
                    loss_info['actor/action_pg_loss'] =  loss_info['actor/action_pg_loss'] + action_pg_loss.detach().item()
                    loss_info['actor/action_pg_clipfrac'] = loss_info['actor/action_pg_clipfrac'] + action_pg_clipfrac.detach().item()
                    loss_info['actor/action_ppo_kl'] = loss_info['actor/action_ppo_kl'] + action_ppo_kl.detach().item()

                    sync_context.__exit__(None, None, None)
                append_to_dict(metrics, loss_info)

            grad_norm = self._optimizer_step()
            data = {'actor/grad_norm': grad_norm.detach().item()}
            append_to_dict(metrics, data)
            torch.cuda.empty_cache()
        self.actor_optimizer.zero_grad()
        self.value_head_optimizer.zero_grad()
        torch.cuda.synchronize()
        torch.distributed.barrier()
        torch.cuda.empty_cache()
        return metrics


    def compute_entropy(self, bacth_data: DataProto):
        
        if bacth_data.meta_info['train_mode'] ==True:
            self.actor_module.train()
            print("train mode")
        else:
            self.actor_module.eval()
            print("eval mode")

        assert self.config.ppo_mini_batch_size % self.config.ppo_micro_batch_size == 0
        self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size
        temperature = bacth_data.meta_info['temperature']  # temperature must be in the data.meta_info to avoid slient error

        select_keys = ['responses', 'input_ids', 'attention_mask', 'pixel_values', "finish_step"]
        if self.config.use_proprio:
            select_keys.append("proprio")
        batch = bacth_data.select(batch_keys=select_keys).batch

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        dataloader = batch.split(self.config.ppo_mini_batch_size)
        print("dataloader_length:", len(dataloader))
        
        metrics = {}
        for batch_idx, data in enumerate(dataloader):
            # split batch into micro_batches
            mini_batch = data
            if self.config.use_dynamic_bsz:
                max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
            else:
                # split batch into micro_batches
                micro_batches = mini_batch.split(self.config.ppo_micro_batch_size)

            for data in micro_batches:
                data = data.cuda()  # actor device is cpu when using offload
                responses = data['responses']
                response_length = responses.size(1) *  responses.size(2)
                finish_step = data['finish_step'] * self.config.action_token_len
                steps = torch.arange(response_length, device=data['responses'].device)  # (traj_len,)
                steps_expanded = steps.unsqueeze(0).expand(data['responses'].size(0), -1)
                response_mask = steps_expanded < finish_step.unsqueeze(1)  # (batch_size, traj_len)
                

                with torch.no_grad():
                    entropy = self._forward_micro_batch_entropy(micro_batch=data, temperature=temperature)
                    entropy_loss = verl_F.masked_mean(entropy, response_mask)

                if bacth_data.meta_info['is_filtered'] and bacth_data.meta_info['train_mode']:
                    data = {
                        'actor_after/entropy_loss_train': entropy_loss.detach().item(),
                    }
                    append_to_dict(metrics, data)
                elif bacth_data.meta_info['is_filtered'] and not bacth_data.meta_info['train_mode']:
                    data = {
                        'actor_after/entropy_loss_eval': entropy_loss.detach().item(),
                    }
                    append_to_dict(metrics, data)
                elif not bacth_data.meta_info['is_filtered'] and bacth_data.meta_info['train_mode']:
                    data = {
                        'actor_before/entropy_loss_train': entropy_loss.detach().item(),
                    }
                    append_to_dict(metrics, data)
                elif not bacth_data.meta_info['is_filtered'] and not bacth_data.meta_info['train_mode']:
                    data = {
                        'actor_before/entropy_loss_eval': entropy_loss.detach().item(),
                    }
                    append_to_dict(metrics, data)
                        
                
        torch.cuda.synchronize()
        torch.distributed.barrier()
        torch.cuda.empty_cache()
        return metrics



def _flow_chunk_ranges(total_length: int, chunk_size: int) -> tuple[tuple[int, int], ...]:
    """Return a fixed chunk schedule independent of per-trajectory masks."""
    if isinstance(total_length, bool) or not isinstance(total_length, int) or total_length <= 0:
        raise ValueError(f"total_length must be a positive integer, got {total_length!r}.")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")
    return tuple(
        (start, min(start + chunk_size, total_length))
        for start in range(0, total_length, chunk_size)
    )



class FlowPPOActor(BasePPOActor):
    """Train continuous actions with transition-level PPO."""

    def __init__(self, config, processor, actor_module, actor_optimizer=None,
                 value_head_optimizer=None):
        """Bind the Flow runtime."""
        super().__init__(config)
        validate_vla_action_mode(config.get("vla", None), config.action_mode)
        if not is_flow_action_mode(config.action_mode):
            raise ValueError("FlowPPOActor requires action_mode='flow'.")
        self.processor = processor
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self.value_head_optimizer = value_head_optimizer
        self.flow_runtime = FlowRuntimeConfig.from_config(config)

    def _iter_minibatches(self, batch):
        """Apply the configured number of PPO epochs and shuffle each epoch."""
        epochs = int(self.config.get("ppo_epochs", 1))
        if epochs < 1:
            raise ValueError("ppo_epochs must be positive.")
        for _ in range(epochs):
            epoch_batch = batch
            if self.config.get("shuffle", True):
                epoch_batch = batch[torch.randperm(batch.batch_size[0])]
            yield from epoch_batch.split(self.config.ppo_mini_batch_size)

    def compute_log_prob(self, data: DataProto):
        """Score the stored denoising transition under this policy."""
        self.actor_module.eval()
        batch_size, traj_len = data.batch["responses"].shape[:2]
        device = next(self.actor_module.parameters()).device
        names = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw",
                 "flow_x_t", "flow_x_next", "flow_denoise_index")
        flat = {name: data.batch[name].reshape(batch_size * traj_len, *data.batch[name].shape[2:])
                for name in names}
        outputs = []
        chunk_size = int(self.config.get("traj_mini_batch_size", 16))
        with torch.no_grad():
            for start, end in _flow_chunk_ranges(batch_size * traj_len, chunk_size):
                inputs = {name: tensor[start:end].to(device) for name, tensor in flat.items()}
                log_probs, *_ = self._forward_flow_update(**inputs)
                outputs.append(log_probs.sum(dim=-1))
        return torch.cat(outputs).reshape(batch_size, traj_len)


    def _optimizer_step(self):
        """Clip mixed-precision gradients and step disjoint policy/value optimizers."""
        assert self.config.grad_clip is not None

        grad_norm = clip_grad_norm_mixed_(self.actor_module, max_norm=self.config.grad_clip)

        self.actor_optimizer.step()
        self.value_head_optimizer.step()
        return grad_norm


    def _forward_flow_update(
        self,
        *,
        input_ids,
        attention_mask,
        pixel_values,
        image_grid_thw,
        flow_x_t,
        flow_x_next,
        flow_denoise_index,
    ):
        """Replay one stored transition within a single root FSDP forward."""
        from verl.utils.vla_utils.qwen_flow import replay_qwen_flow_policy

        # Prefix caches, action projections and values must share the same
        # parameter lifetime inside that forward.
        with torch.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=input_ids.is_cuda):
            log_probs, values, _, velocity = replay_qwen_flow_policy(
                self.actor_module,
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                flow_x_t=flow_x_t,
                flow_x_next=flow_x_next,
                denoise_index=flow_denoise_index,
                runtime_config=self.flow_runtime,
                attn_mode=self.config.attn_mode,
                value_choice=self.config.value_choice,
            )
        if torch.is_grad_enabled() and (not log_probs.requires_grad or not values.requires_grad):
            raise RuntimeError("Flow actor/value outputs must require gradients during PPO replay.")
        return log_probs, values, velocity

    def _forward_flow_two_steps(self, inputs):
        """Replay both executed SDE transitions and the value within a single root FSDP forward."""
        from verl.utils.vla_utils.qwen_flow import replay_qwen_flow_policy

        inputs = dict(inputs)
        inputs["denoise_index"] = inputs.pop("flow_denoise_index")
        inputs["second_denoise_index"] = inputs.pop("flow_second_denoise_index")
        ids = inputs["input_ids"]
        with torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16, enabled=ids.is_cuda):
            log_probs, values, _, velocity, (second_log_probs, _) = replay_qwen_flow_policy(
                self.actor_module, **inputs, runtime_config=self.flow_runtime,
                attn_mode=self.config.attn_mode, value_choice=self.config.value_choice,
            )
        if torch.is_grad_enabled() and not (
            log_probs.requires_grad and second_log_probs.requires_grad and values.requires_grad
        ):
            raise RuntimeError("Flow actor/value outputs must require gradients during PPO replay.")
        return log_probs, values, velocity, second_log_probs


    def update_policy(self, data: DataProto):
        """Update Flow transitions and the value head."""
        self.actor_module.train()
        self.actor_module.value_head.train()
        if self.config.ppo_mini_batch_size % self.config.ppo_micro_batch_size != 0:
            raise ValueError("ppo_mini_batch_size must be divisible by ppo_micro_batch_size.")
        if self.config.ppo_micro_batch_size != 1:
            raise ValueError("Qwen Flow RL currently requires ppo_micro_batch_size=1.")
        self.gradient_accumulation = (
            self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size
        )
        required_keys = [
            "responses",
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_grid_thw",
            "flow_x_t",
            "flow_x_next",
            "flow_denoise_index",
            "old_log_probs",
            "old_per_token_log_probs",
            "advantages",
            "finish_step",
            "old_values",
            "returns",
        ]
        # With flow_sde_steps=2 the rollout executes two SDE transitions per decision.
        # Each has one PPO ratio per action on the decision's advantage.
        two_steps = "flow_second_x_t" in data.batch.keys()
        if two_steps:
            required_keys.extend(
                ["flow_second_x_t", "flow_second_x_next", "flow_second_denoise_index", "flow_second_log_probs"]
            )
        missing = [key for key in required_keys if key not in data.batch.keys()]
        if missing:
            raise KeyError(f"Flow PPO batch is missing required keys: {missing}")
        batch = data.select(batch_keys=required_keys).batch
        metrics = {}

        for mini_batch in self._iter_minibatches(batch):
            micro_batches = mini_batch.split(self.config.ppo_micro_batch_size)
            self.gradient_accumulation = len(micro_batches)
            self.actor_optimizer.zero_grad()
            self.value_head_optimizer.zero_grad()

            for micro_index, micro_batch in enumerate(micro_batches):
                micro_batch = micro_batch.to(next(self.actor_module.parameters()).device)
                batch_size, traj_len = micro_batch["responses"].shape[:2]
                if batch_size != 1:
                    raise ValueError(
                        f"Flow PPO micro batches must contain one trajectory, got {batch_size}."
                    )
                finish_step = torch.ceil(
                    micro_batch["finish_step"] / self.config.action_chunks_len
                ).long()
                steps = torch.arange(
                    traj_len, device=micro_batch["responses"].device
                )
                response_mask = steps.unsqueeze(0) < finish_step.unsqueeze(1)
                response_mask_sum = response_mask.sum().clamp_min(1)

                flat_inputs = {
                    "input_ids": micro_batch["input_ids"].reshape(
                        batch_size * traj_len, *micro_batch["input_ids"].shape[2:]
                    ),
                    "attention_mask": micro_batch["attention_mask"].reshape(
                        batch_size * traj_len, *micro_batch["attention_mask"].shape[2:]
                    ),
                    "pixel_values": micro_batch["pixel_values"].reshape(
                        batch_size * traj_len, *micro_batch["pixel_values"].shape[2:]
                    ),
                    "image_grid_thw": micro_batch["image_grid_thw"].reshape(
                        batch_size * traj_len, *micro_batch["image_grid_thw"].shape[2:]
                    ),
                    "flow_x_t": micro_batch["flow_x_t"].reshape(
                        batch_size * traj_len, *micro_batch["flow_x_t"].shape[2:]
                    ),
                    "flow_x_next": micro_batch["flow_x_next"].reshape(
                        batch_size * traj_len, *micro_batch["flow_x_next"].shape[2:]
                    ),
                    "flow_denoise_index": micro_batch["flow_denoise_index"].reshape(-1),
                }
                if two_steps:
                    for name in ("flow_second_x_t", "flow_second_x_next"):
                        flat_inputs[name] = micro_batch[name].reshape(
                            batch_size * traj_len, *micro_batch[name].shape[2:]
                        )
                    flat_inputs["flow_second_denoise_index"] = micro_batch["flow_second_denoise_index"].reshape(-1)
                    # The rollout stores one log-density per action of the second step.
                    old_second_log_probs = micro_batch["flow_second_log_probs"].reshape(
                        -1, micro_batch["flow_second_log_probs"].shape[-1]
                    )
                core_algos.check_joint_action_log_probs(
                    micro_batch["old_log_probs"], micro_batch["old_per_token_log_probs"]
                )
                # One PPO ratio per action: its D-dimensional Gaussian log-density.
                old_log_probs = micro_batch["old_per_token_log_probs"].reshape(
                    -1, micro_batch["old_per_token_log_probs"].shape[-1]
                )
                old_values = micro_batch["old_values"].reshape(-1)
                advantages = micro_batch["advantages"].reshape(-1)
                returns = micro_batch["returns"].reshape(-1)
                flat_mask = response_mask.reshape(-1)

                loss_info = {
                    "actor/value_loss": 0.0,
                    "actor/value_clipfrac": 0.0,
                    "actor/action_pg_loss": 0.0,
                    "actor/action_pg_clipfrac": 0.0,
                    "actor/action_ppo_kl": 0.0,
                    "actor/loss": 0.0,
                    "actor/flow_old_logprob_mean": 0.0,
                    "actor/flow_new_logprob_mean": 0.0,
                    "actor/flow_log_ratio_min": float("inf"),
                    "actor/flow_log_ratio_mean": 0.0,
                    "actor/flow_log_ratio_max": float("-inf"),
                    "actor/flow_ratio_min": float("inf"),
                    "actor/flow_ratio_mean": 0.0,
                    "actor/flow_ratio_max": float("-inf"),
                    "actor/flow_velocity_norm": 0.0,
                    "actor/flow_finite_fraction": 0.0,
                }
                if two_steps:
                    loss_info.update(
                        {"actor/second_pg_loss": 0.0, "actor/second_pg_clipfrac": 0.0, "actor/second_ppo_kl": 0.0}
                    )
                chunk_size = int(self.config.traj_mini_batch_size)
                # FSDP requires every rank to execute the same ordered sequence
                # of wrapped-module forwards/backwards.  Rollouts are padded to
                # a common traj_len, so always replay every padded chunk and use
                # response_mask only to zero its loss.  Never short-circuit this
                # loop based on a rank-local finish_step.
                for start, end in _flow_chunk_ranges(
                    batch_size * traj_len, chunk_size
                ):
                    # Every rank defers the same chunks, including padded ones.
                    # The final backward flushes all accumulated FSDP gradients.
                    is_last_backward = (micro_index == len(micro_batches) - 1
                                        and end == batch_size * traj_len)
                    no_sync = getattr(self.actor_module, "no_sync", None)
                    defer_sync = self.config.get("accumulation_no_sync", False) and not is_last_backward
                    sync_context = no_sync() if defer_sync and no_sync is not None else contextlib.nullcontext()
                    with sync_context:
                        mask = flat_mask[start:end].unsqueeze(0)
                        valid_count = mask.sum()
                        if two_steps:
                            new_log_probs, value_preds, velocity, second_log_probs = self._forward_flow_two_steps(
                                {name: tensor[start:end] for name, tensor in flat_inputs.items()}
                            )
                        else:
                            (
                                new_log_probs,
                                value_preds,
                                velocity,
                            ) = self._forward_flow_update(
                                input_ids=flat_inputs["input_ids"][start:end],
                                attention_mask=flat_inputs["attention_mask"][start:end],
                                pixel_values=flat_inputs["pixel_values"][start:end],
                                image_grid_thw=flat_inputs["image_grid_thw"][start:end],
                                flow_x_t=flat_inputs["flow_x_t"][start:end],
                                flow_x_next=flat_inputs["flow_x_next"][start:end],
                                flow_denoise_index=flat_inputs["flow_denoise_index"][start:end],
                            )
                        old_lp = old_log_probs[start:end].unsqueeze(0)
                        new_lp = new_log_probs.unsqueeze(0)
                        advantage = advantages[start:end].unsqueeze(0)
                        old_value = old_values[start:end].unsqueeze(0)
                        return_value = returns[start:end].unsqueeze(0)
                        value_pred = value_preds.unsqueeze(0)
                        weight = valid_count / response_mask_sum

                        action_advantage = core_algos.expand_decision_tensor(advantage, new_lp)
                        action_mask = core_algos.expand_decision_tensor(mask, new_lp)
                        action_loss, action_clipfrac, action_kl = core_algos.compute_policy_loss(
                            old_log_prob=old_lp, log_prob=new_lp, advantages=action_advantage,
                            eos_mask=action_mask, clip_ratio_high=self.config.clip_ratio_high,
                            clip_ratio_low=self.config.clip_ratio_low,
                        )
                        value_loss, value_clipfrac = core_algos.compute_value_loss(
                            vpreds=value_pred,
                            returns=return_value,
                            values=old_value,
                            eos_mask=mask,
                            high_clip_ratio=self.config.clip_ratio_high,
                            low_clip_ratio=self.config.clip_ratio_low,
                        )
                        action_loss = action_loss * weight
                        action_clipfrac = action_clipfrac * weight
                        action_kl = action_kl * weight
                        value_loss = value_loss * weight
                        value_clipfrac = value_clipfrac * weight
                        policy_loss = action_loss
                        if two_steps:
                            second_lp = second_log_probs.unsqueeze(0)
                            second_loss, second_clipfrac, second_kl = core_algos.compute_policy_loss(
                                old_log_prob=old_second_log_probs[start:end].unsqueeze(0), log_prob=second_lp,
                                advantages=core_algos.expand_decision_tensor(advantage, second_lp),
                                eos_mask=core_algos.expand_decision_tensor(mask, second_lp),
                                clip_ratio_high=self.config.clip_ratio_high,
                                clip_ratio_low=self.config.clip_ratio_low,
                            )
                            second_loss = second_loss * weight
                            second_clipfrac = second_clipfrac * weight
                            second_kl = second_kl * weight
                            # Mean over the two transitions keeps the policy loss scale of one SDE step.
                            policy_loss = (action_loss + second_loss) / 2
                        total_loss = policy_loss + value_loss
                        (total_loss / self.gradient_accumulation).backward()

                    loss_info["actor/loss"] += total_loss.detach().item()
                    loss_info["actor/value_loss"] += value_loss.detach().item()
                    loss_info["actor/value_clipfrac"] += value_clipfrac.detach().item()
                    loss_info["actor/action_pg_loss"] += action_loss.detach().item()
                    loss_info["actor/action_pg_clipfrac"] += action_clipfrac.detach().item()
                    loss_info["actor/action_ppo_kl"] += action_kl.detach().item()
                    if two_steps:
                        loss_info["actor/second_pg_loss"] += second_loss.detach().item()
                        loss_info["actor/second_pg_clipfrac"] += second_clipfrac.detach().item()
                        loss_info["actor/second_ppo_kl"] += second_kl.detach().item()
                    # Empty padded chunks still participate in forward/backward,
                    # but must not perform reductions over an empty valid set.
                    valid = mask.squeeze(0)
                    if valid.any():
                        log_ratio = (
                            new_log_probs.detach() - old_log_probs[start:end]
                        )[valid]
                        ratio = log_ratio.exp()
                        finite = torch.isfinite(new_log_probs.detach()).float().mean()
                        chunk_weight = weight.item()
                        loss_info["actor/flow_old_logprob_mean"] += (
                            old_lp.detach()[0, valid].mean().item() * chunk_weight
                        )
                        loss_info["actor/flow_new_logprob_mean"] += (
                            new_log_probs.detach()[valid].mean().item() * chunk_weight
                        )
                        loss_info["actor/flow_log_ratio_min"] = min(
                            loss_info["actor/flow_log_ratio_min"], log_ratio.min().item()
                        )
                        loss_info["actor/flow_log_ratio_mean"] += (
                            log_ratio.mean().item() * chunk_weight
                        )
                        loss_info["actor/flow_log_ratio_max"] = max(
                            loss_info["actor/flow_log_ratio_max"], log_ratio.max().item()
                        )
                        loss_info["actor/flow_ratio_min"] = min(
                            loss_info["actor/flow_ratio_min"], ratio.min().item()
                        )
                        loss_info["actor/flow_ratio_mean"] += (
                            ratio.mean().item() * chunk_weight
                        )
                        loss_info["actor/flow_ratio_max"] = max(
                            loss_info["actor/flow_ratio_max"], ratio.max().item()
                        )
                        loss_info["actor/flow_velocity_norm"] += (
                            velocity.detach().float().norm(dim=-1).mean().item()
                            * chunk_weight
                        )
                        loss_info["actor/flow_finite_fraction"] += (
                            finite.item() * chunk_weight
                        )

                for key in (
                    "actor/flow_log_ratio_min",
                    "actor/flow_log_ratio_max",
                    "actor/flow_ratio_min",
                    "actor/flow_ratio_max",
                ):
                    if not math.isfinite(loss_info[key]):
                        loss_info[key] = 0.0
                append_to_dict(metrics, loss_info)

            grad_norm = self._optimizer_step()
            append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})
            torch.cuda.empty_cache()

        self.actor_optimizer.zero_grad()
        self.value_head_optimizer.zero_grad()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        torch.cuda.empty_cache()
        return metrics
