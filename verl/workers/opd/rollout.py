"""OPD rollout augmentation for teacher-specific inputs."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

from verl.utils.vla_utils.action_tokens import validate_action_token_range
from verl.workers.rollout.rob_rollout import (
    RobHFRollout,
    FlowHFRollout,
    center_crop_image,
    prepare_robotwin_image,
)


class OPDTeacherInputMixin:
    """Encode observations with the teacher's own processor for either action family."""

    continuous_actions = False

    def __init__(self, module, config, teacher_config, opd_config):
        self.teacher_config = teacher_config
        self.opd_config = opd_config
        super().__init__(module=module, config=config)
        self._build_teacher_processor()

    def _build_teacher_processor(self):
        teacher_path = self.teacher_config.model.path
        processor = AutoProcessor.from_pretrained(teacher_path, local_files_only=True)
        action_token_ids = [] if self.continuous_actions else validate_action_token_range(
            processor.tokenizer, context='Teacher OFT checkpoint'
        )

        self.teacher_processor = processor
        self.teacher_action_0_id = action_token_ids[0] if action_token_ids else None

    def _augment_step_data(self, step_data, inputs, task_descriptions):
        step_data.update(self.process_teacher_input(inputs, task_descriptions))

    def _extra_history_keys(self):
        return super()._extra_history_keys() + (
            'teacher_input_ids',
            'teacher_attention_mask',
            'teacher_pixel_values',
            'teacher_image_grid_thw',
        )

    def process_teacher_input(self, inputs: list, task_descriptions: list):
        batch_size = len(inputs)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        pad_id = self.teacher_processor.tokenizer.pad_token_id
        input_ids_list = []
        pixel_values_list = []
        image_grid_thw_list = []

        for input_data, task_description in zip(inputs, task_descriptions):
            is_robotwin = 'robotwin' in self.config.task_suite_name.lower()
            images = [Image.fromarray(input_data['full_image']).convert('RGB')]
            if is_robotwin:
                images[0] = prepare_robotwin_image(
                    images[0],
                    self.config.image_size,
                    center_crop=getattr(self.config, 'center_crop', False),
                )
            elif getattr(self.config, 'center_crop', False):
                images[0] = center_crop_image(images[0])

            if getattr(self.config, 'num_images_in_input', 1) > 1:
                if is_robotwin:
                    for key, value in input_data.items():
                        if 'wrist' in key and isinstance(value, np.ndarray):
                            images.append(
                                prepare_robotwin_image(
                                    Image.fromarray(value).convert('RGB'),
                                    self.config.image_size,
                                    center_crop=getattr(self.config, 'center_crop', False),
                                )
                            )
                elif 'wrist_image' in input_data:
                    wrist_image = Image.fromarray(input_data['wrist_image']).convert('RGB')
                    if getattr(self.config, 'center_crop', False):
                        wrist_image = center_crop_image(wrist_image)
                    images.append(wrist_image)

            prompt_content = [
                {'type': 'image', 'image': image} for image in images
            ]
            prompt_content.append({'type': 'text', 'text': task_description})
            encoded = self.teacher_processor.apply_chat_template(
                [{'role': 'user', 'content': prompt_content}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors='pt',
            )
            input_ids_list.append(encoded.input_ids[0].to(device))
            pixel_values_list.append(encoded.pixel_values.to(device))
            image_grid_thw_list.append(encoded.image_grid_thw[0].to(device))

        max_prompt_len = max(
            max(ids.size(0) for ids in input_ids_list), self.config.max_prompt_length
        )
        action_token_num = self.config.action_chunks_len * self.config.action_token_len
        tail_tokens = [] if self.continuous_actions else [self.teacher_action_0_id] * action_token_num
        tail = torch.tensor(tail_tokens, dtype=torch.long, device=device)
        input_ids = torch.full(
            (batch_size, max_prompt_len + tail.size(0)),
            pad_id,
            dtype=torch.long,
            device=device,
        )
        attention_mask = torch.zeros_like(input_ids)
        for index, ids in enumerate(input_ids_list):
            length = ids.size(0)
            input_ids[index, max_prompt_len - length:max_prompt_len] = ids
            attention_mask[index, max_prompt_len - length:max_prompt_len] = 1
            input_ids[index, max_prompt_len:] = tail
            attention_mask[index, max_prompt_len:] = 1

        teacher_data = {
            'teacher_input_ids': input_ids,
            'teacher_attention_mask': attention_mask,
            'teacher_pixel_values': torch.stack(
                [pixels.to(torch.bfloat16) for pixels in pixel_values_list], dim=0
            ),
            'teacher_image_grid_thw': torch.stack(image_grid_thw_list, dim=0),
        }
        return teacher_data


class RobOPDRollout(OPDTeacherInputMixin, RobHFRollout):
    """OFT rollout with teacher-specific categorical action placeholders."""

    # Same float32 normalization as RobDataParallelOPDActor.
    action_logprob_dtype = torch.float32


class FlowOPDRollout(OPDTeacherInputMixin, FlowHFRollout):
    """Flow rollout retaining SDE replay fields and a teacher-owned prefix."""

    continuous_actions = True
    policy_only = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from verl.utils.vla_utils.action_normalization import resolve_action_normalization

        # Both Gaussian means must use the same normalized action coordinates.
        checkpoint = Path(self.teacher_config.model.path)
        stats_root = checkpoint.parent if checkpoint.name == "tfmr" else checkpoint
        path = self.teacher_config.get("data_status") or str(stats_root / "stats_data.json")
        with open(path) as stream:
            stats = json.load(stream)
        key = self.config.unnorm_key
        if key not in stats and len(stats) == 1:
            key = next(iter(stats))
        if key not in stats:
            raise ValueError(f"Teacher action statistics lack normalization key {key!r}: {path}")
        teacher = resolve_action_normalization(stats[key]["action"], context=f"{path}:{key}.action")
        student = (self.action_normalization_type, self.action_mask, self.action_low, self.action_high)
        if teacher[0] != student[0] or any(
            not np.array_equal(a, b) for a, b in zip(teacher[1:], student[1:])
        ):
            raise ValueError("Flow OPD teacher/student action normalization must match.")
