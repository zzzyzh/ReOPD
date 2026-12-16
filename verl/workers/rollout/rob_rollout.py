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
import os
import contextlib
import torch
import torch.nn.functional as F
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from verl.workers.actor.action_tokenizer import ActionTokenizer
from verl.utils.vla_utils.flow_matching import FlowRuntimeConfig
import torch.distributed
from tensordict import TensorDict
from torch import nn
from torch.nn.utils.rnn import pad_sequence
import sys
import importlib
from einops import rearrange
from verl import DataProto
from verl.utils.torch_functional import get_eos_mask
import verl.utils.torch_functional as verl_F
from .base import BaseRollout

from transformers import GenerationConfig, AutoProcessor

from PIL import Image
from torchvision.transforms import functional as TVF


def _libero_util(name):
    """Load LIBERO only when a LIBERO rollout actually uses it."""
    from verl.utils import libero_utils
    return getattr(libero_utils, name)


def save_rollout_video(*args, **kwargs):
    return _libero_util("save_rollout_video")(*args, **kwargs)


def get_libero_env(*args, **kwargs):
    return _libero_util("get_libero_env")(*args, **kwargs)


def get_libero_dummy_action(*args, **kwargs):
    return _libero_util("get_libero_dummy_action")(*args, **kwargs)


def get_libero_image(*args, **kwargs):
    return _libero_util("get_libero_image")(*args, **kwargs)


def get_libero_wrist_image(*args, **kwargs):
    return _libero_util("get_libero_wrist_image")(*args, **kwargs)


def quat2axisangle(*args, **kwargs):
    return _libero_util("quat2axisangle")(*args, **kwargs)


def normalize_gripper_action(*args, **kwargs):
    return _libero_util("normalize_gripper_action")(*args, **kwargs)


def invert_gripper_action(*args, **kwargs):
    return _libero_util("invert_gripper_action")(*args, **kwargs)
    
from verl.utils.vla_utils import (
    is_flow_action_mode,
    get_action_normalization_type,
    validate_vla_action_mode,
)
from verl.utils.vla_utils.action_normalization import (
    binarize_gripper_actions,
    ensure_action_normalization_compatible,
    resolve_action_normalization,
    unnormalize_actions as unnormalize_action_array,
)

import numpy as np
from PIL import Image
# import tensorflow as tf
from collections import deque
import random
import yaml
from pathlib import Path
torch.set_printoptions(threshold=10_0000000)

import threading
import queue
import gc
import ctypes
from collections import defaultdict
import traceback
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# For Libero multiprocessing
import multiprocessing
from multiprocessing import Process, Queue

__all__ = ['RobotHFRolloutBase', 'RobHFRollout', 'FlowHFRollout']

# Environment initialization lock for Robotwin
_ENV_INIT_LOCK = threading.Lock()
_ROBOTWIN_RENDERER_HOOK_LOCK = threading.RLock()
_ROBOTWIN_RENDERER_HOOK_INSTALLED = False
_ROBOTWIN_RENDERER_HOOK_STATE = None


def _release_robotwin_host_memory():
    """Return freed simulator allocations to the OS between rollout calls."""
    gc.collect()
    if not sys.platform.startswith("linux"):
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except (AttributeError, OSError):
        # Environment cleanup is still correct on non-glibc Linux systems;
        # only the optional RSS trimming is unavailable.
        pass


def _install_robotwin_renderer_reuse():
    """Keep one SAPIEN renderer alive in each RoboTwin rollout worker."""
    global _ROBOTWIN_RENDERER_HOOK_INSTALLED, _ROBOTWIN_RENDERER_HOOK_STATE

    with _ROBOTWIN_RENDERER_HOOK_LOCK:
        if _ROBOTWIN_RENDERER_HOOK_INSTALLED:
            return

        import sapien as sapien_package
        import sapien.core as sapien_core
        import sapien.render as sapien_render

        original_renderer = sapien_core.SapienRenderer
        sapien_render.set_ray_tracing_denoiser("none")
        original_set_global_config = sapien_render.set_global_config
        state = {"renderer": None, "global_configured": False}

        def set_global_config_once(*args, **kwargs):
            with _ROBOTWIN_RENDERER_HOOK_LOCK:
                if not state["global_configured"]:
                    original_set_global_config(*args, **kwargs)
                    state["global_configured"] = True

        def get_shared_renderer(*args, **kwargs):
            with _ROBOTWIN_RENDERER_HOOK_LOCK:
                if state["renderer"] is None:
                    if not state["global_configured"]:
                        original_set_global_config(
                            max_num_materials=50000,
                            max_num_textures=50000,
                        )
                        state["global_configured"] = True
                    state["renderer"] = original_renderer(*args, **kwargs)
                return state["renderer"]

        sapien_render.set_global_config = set_global_config_once
        sapien_core.SapienRenderer = get_shared_renderer
        sapien_package.SapienRenderer = get_shared_renderer
        _ROBOTWIN_RENDERER_HOOK_STATE = state
        _ROBOTWIN_RENDERER_HOOK_INSTALLED = True

OPENVLA_V01_SYSTEM_PROMPT = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)


def center_crop_image(img):
    width, height = img.size
    crop_scale = 0.9
    crop_h = int(height * crop_scale)
    crop_w = int(width * crop_scale)
    img = TVF.center_crop(img, [crop_h, crop_w])
    img = TVF.resize(img, [height, width])
    return img


def prepare_robotwin_image(img, image_size, center_crop=False):
    """Match the SimpleVLA/Warmup crop-area contract for RoboTwin images."""
    if center_crop:
        width, height = img.size
        crop_side_scale = 0.9 ** 0.5
        crop_width = int(width * crop_side_scale)
        crop_height = int(height * crop_side_scale)
        left = (width - crop_width) // 2
        top = (height - crop_height) // 2
        img = TVF.crop(img, top, left, crop_height, crop_width)

    return TVF.resize(img, [image_size, image_size])


def _validate_robotwin_rollout_planner():
    """Fail fast when the expert-only Curobo files are active during RL rollout."""
    planner_module = importlib.import_module("envs.robot.planner")
    robot_module = importlib.import_module("envs.robot.robot")
    planner_uses_mplib = callable(
        getattr(planner_module.CuroboPlanner, "initialize_mplib", None)
    )
    robot_initializes_mplib = (
        "initialize_mplib" in robot_module.Robot.set_planner.__code__.co_names
    )
    if planner_uses_mplib and robot_initializes_mplib:
        return

    raise RuntimeError(
        "RoboTwin RL rollout requires the SimpleVLA-RL MPLib overlay, but the "
        "active envs/robot/planner.py and robot.py are the expert Curobo variant. "
        "Restore those two active files from SimpleVLA-RL before starting RL; "
        "seed prefiltering is a separate expert-only workflow."
    )


def get_robotwin2_task(task_name, config):
    """Get robotwin 2.0 task"""
    _install_robotwin_renderer_reuse()

    robotwin2_path = os.path.join(os.path.dirname(__file__), '..', '..', 'utils', 'envs', 'robotwin2')
    if robotwin2_path not in sys.path:
        sys.path.append(robotwin2_path)
        
    robotwin2_utils_path = os.path.join(os.path.dirname(__file__), '..', '..', 'utils', 'envs', 'robotwin2', "description", "utils")
    if robotwin2_utils_path not in sys.path:
        sys.path.append(robotwin2_utils_path)

    _validate_robotwin_rollout_planner()

    from envs import CONFIGS_PATH
    
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except:
        raise SystemExit(f"No Task: {task_name}")
    
    task_config = config.get('twin2_task_config', 'demo_randomized')
    config_file = os.path.join(robotwin2_path, f"task_config/{task_config}.yml")
    
    with open(config_file, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)
    
    args['task_name'] = task_name
    args['task_config'] = task_config
    args['ckpt_setting'] = config.get('twin2_ckpt_setting', 'demo_randomized')
    
    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")
    
    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)
    
    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise ValueError("No embodiment files")
        if not os.path.isabs(robot_file):
            robot_file = os.path.join(robotwin2_path, robot_file)
        return robot_file
    
    def get_embodiment_config(robot_file):
        robot_config_file = os.path.join(robot_file, "config.yml")
        with open(robot_config_file, "r", encoding="utf-8") as f:
            embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
        return embodiment_args
    
    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise ValueError("embodiment items should be 1 or 3")
    
    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])
    
    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        _camera_config = yaml.load(f.read(), Loader=yaml.FullLoader)
    
    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = _camera_config[head_camera_type]["h"]
    args["head_camera_w"] = _camera_config[head_camera_type]["w"]
    
    args["eval_mode"] = True
    args["eval_video_log"] = False
    args["render_freq"] = 0
    args['instruction_type'] = config.get('twin2_instruction_type', 'unseen')
    
    return env_instance, args

def encode_obs(observation):
    """Post-Process Observation for robotwin 2.0"""
    return observation


class RobotwinEnvWrapper:
    """Thread-safe wrapper for one RoboTwin 2.0 environment."""
    def __init__(self, task_name, trial_id, trial_seed, config, version="2.0"):
        self.task_name = task_name
        self.trial_id = trial_id
        self.trial_seed = trial_seed
        self.config = config
        self.version = version
        self.env = None
        self.args = None
        self.active = True
        self.complete = False
        self.finish_step = 0
        self.lock = threading.Lock()
        self.instruction = None
        self.numpy_rng_lock = None
        
    def initialize(self):
        """Initialize the environment"""
        with _ENV_INIT_LOCK:
            with self.lock:
                if self.version != "2.0":
                    raise ValueError("Only RoboTwin 2.0 is supported")

                self.env, self.args = get_robotwin2_task(self.task_name, self.config)
                self.env.setup_demo(
                    now_ep_num=self.trial_id,
                    seed=self.trial_seed,
                    is_test=True,
                    **self.args,
                )
                episode_info = self.env.get_info()
                from generate_episode_instructions import generate_episode_descriptions
                descriptions = generate_episode_descriptions(
                    self.task_name, [episode_info], 1, seed=self.trial_id
                )
                candidates = descriptions[0][self.args["instruction_type"]]
                self.instruction = str(np.random.choice(candidates))
                self.env.set_instruction(instruction=self.instruction)
                self.numpy_rng_state = np.random.get_state()
                self.torch_rng_state = bytes(torch.get_rng_state().numpy())
                
    def get_obs(self):
        """Get observation from environment"""
        with self.lock:
            if self.env is None:
                raise RuntimeError("RoboTwin environment is not initialized")
            return self.env.get_obs()
    
    def get_instruction(self):
        """Get instruction for the task"""
        with self.lock:
            if self.instruction is None:
                raise RuntimeError("RoboTwin instruction is unavailable before initialization")
            return self.instruction

    def step_uses_numpy_rng(self, action):
        """Detect the random jitter used by compress_path for stationary arms."""
        with self.lock:
            action = np.asarray(action)
            left = np.asarray(self.env.robot.get_left_arm_jointState())
            right = np.asarray(self.env.robot.get_right_arm_jointState())
            left_dim, right_dim = len(left) - 1, len(right) - 1
            rng = np.random.get_state()
            try:
                self.env.compress_path(np.vstack((left[:-1], action[:, :left_dim])))
                self.env.compress_path(np.vstack((right[:-1], action[:, left_dim + 1:left_dim + right_dim + 1])))
                after = np.random.get_state()
                return rng[2:] != after[2:] or not np.array_equal(rng[1], after[1])
            finally:
                np.random.set_state(rng)
            
    def step(self, action):
        """Execute action in environment"""
        rng_context = self.numpy_rng_lock if self.numpy_rng_lock is not None else contextlib.nullcontext()
        with self.lock, rng_context:
            if self.env is None:
                raise RuntimeError("RoboTwin environment is not initialized")
            action = np.asarray(action)
            expected_shape = (
                int(self.config.action_chunks_len),
                int(self.config.action_token_len),
            )
            if action.shape != expected_shape:
                raise ValueError(f"Expected action shape {expected_shape}, got {action.shape}")
            if not np.isfinite(action).all():
                raise ValueError("RoboTwin action contains NaN or Inf")

            if self.env.eval_mode and not self.env.render_freq and not self.env.crazy_random_light:
                # No image is consumed inside this headless action chunk.
                # Synchronize camera poses once in get_obs instead of on every
                # physics substep; animated lighting keeps its original updates.
                had_render_override = "_update_render" in self.env.__dict__
                render_override = self.env.__dict__.get("_update_render")
                self.env._update_render = lambda: None
                try:
                    self.env.take_action(action)
                finally:
                    if had_render_override:
                        self.env._update_render = render_override
                    else:
                        del self.env._update_render
            else:
                self.env.take_action(action)
            self.finish_step += action.shape[0]
            done = bool(self.env.eval_success)
            obs = encode_obs(self.env.get_obs())

            if done or self.finish_step >= int(self.env.step_lim):
                self.active = False
                self.complete = done
            return obs, done

    def _close_unlocked(self):
        env, self.env = self.env, None
        if env is not None:
            env.close_env(clear_cache=True)
            
    def close(self):
        """Close the environment"""
        with self.lock:
            self._close_unlocked()

# ================ Libero-specific functions ================

def env_worker(task_name, task_id, trial_id, config, input_queue, output_queue, is_valid, global_steps, max_steps):
    """Worker process for Libero environments."""

    if os.environ.get("LIBERO_PPU_RENDER", "0") == "1":
        os.environ["MUJOCO_EGL_DEVICE_ID"] = os.environ.get("LIBERO_MUJOCO_EGL_DEVICE_ID", "0")
        if os.environ.get("LIBERO_KEEP_CUDA_VISIBLE_DEVICES_FOR_RENDER", "0") != "1":
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    from libero.libero import benchmark
    
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[task_name]()
    task = task_suite.get_task(task_id)
    initial_states = task_suite.get_task_init_states(task_id)
    initial_state = initial_states[trial_id]

    if task_name == "libero_spatial" and task_id == 5:
        initial_state[12] += 0.038
    
    env = None
    while True:
        # try:
        env, task_description = get_libero_env(task, config.model_family, resolution=256)
        break
        # except:
        #     print(f"*** env initialization failed ***")
        #     if env is not None:
        #         try:
        #             env.close()
        #         except Exception as e:
        #             print(f"error when close the env: {e}")
        #     torch.cuda.empty_cache()
        #     gc.collect()
        #     print("gc collect finish")
    
    env.reset()
    obs = env.set_init_state(initial_state)
    
    t = 0
    valid_images = []
    while t < config.num_steps_wait:
        obs, _, _, _ = env.step(get_libero_dummy_action(config.model_family))
        t += 1
        
    if is_valid:
        img = obs["agentview_image"][::-1, ::-1]
        valid_images.append(img)
    
    output_queue.put({
        'type': 'init',
        'obs': obs,
        "task_description": task_description,
        'valid_images': valid_images.copy(),
        'task_file_name': f"{task_name}_task_{task_id}_trial_{trial_id}",
        'active': True,
        'complete': False,
        'finish_step': 0
    })
    
    active = True
    complete = False
    finish_step = 0
    
    while True:
        action = input_queue.get()
        if action is None:
            env.close()
            output_queue.put({'type': 'terminate'})
            break
        
        step_images = []
        for i in range(len(action)):
            a = action[i]
            normalized_action = normalize_gripper_action(a, binarize=True)
            inverted_action = invert_gripper_action(normalized_action)
            obs, reward, done, info = env.step(inverted_action.tolist())
            
            if is_valid:
                img = obs["agentview_image"][::-1, ::-1]
                step_images.append(img)
            
            finish_step += 1
            if done or finish_step >= max_steps:
                active = False
                complete = done
                break
        
        output_data = {
            'type': 'step',
            'obs': obs,
            'active': active,
            'complete': complete,
            'finish_step': finish_step,
            'valid_images': step_images.copy() if is_valid else []
        }
        output_queue.put(output_data)

# ================ Main Rollout Class ================

from dataclasses import dataclass

import json

class RobotHFRolloutBase(BaseRollout):
    """Share observations, environment stepping and trajectory transport across policies."""

    def __init__(self, module: nn.Module, config):
        """Load the processor and normalization shared by robot action policies."""
        super().__init__()
        self.config = config
        action_mode = getattr(config, "action_mode", "oft")
        validate_vla_action_mode(
            getattr(config, "vla", None),
            action_mode,
            model_name=getattr(config, "model_name", None),
            model_family=getattr(config, "model_family", None),
        )
        self.module = module
        self.max_steps = {
            "libero_spatial": self.config.libero_spatial_max_steps,
            "libero_object": self.config.libero_object_max_steps,
            "libero_goal": self.config.libero_goal_max_steps,
            "libero_10": self.config.libero_10_max_steps,
            "libero_90": 512,
            "robotwin2_click_bell": 200,
            "robotwin2_move_can_pot": 200,
            "robotwin2_place_phone_stand": 200,
            "robotwin2_place_a2b_left": 200,
            "robotwin2_place_a2b_right": 200,
            "robotwin2_handover_mic": 200,
            "robotwin2_pick_dual_bottles": 200,
            "robotwin2_lift_pot": 200,
            "robotwin2_put_bottles_dustbin": 800,
            "robotwin2_stack_blocks_two": 400,
            "robotwin2_stack_bowls_two": 400,
            "robotwin2_handover_block": 400,
            "robotwin2_place_empty_cup": 200,
            "robotwin2_shake_bottle": 75,
            "robotwin2_move_stapler_pad": 200,
            "robotwin2_place_container_plate": 150,
            "robotwin2_blocks_ranking_rgb": 600,
            "robotwin2_beat_block_hammer": 200,
            "robotwin2_place_mouse_pad": 200,
            "robotwin2_place_shoe": 250,
            "robotwin2_move_pillbottle_pad": 200,
        }

        self.processor = AutoProcessor.from_pretrained(config.pretrained_checkpoint, local_files_only=True)

        self._init_action_policy()

        statistics_path = self.config.data_status
        with open(statistics_path, 'r') as f:
            self.stats_data = json.load(f)

        requested_dataset_name = self.config.unnorm_key
        if requested_dataset_name in self.stats_data:
            self.dataset_name = requested_dataset_name
        elif len(self.stats_data) == 1:
            self.dataset_name = next(iter(self.stats_data))
            if self.dataset_name != requested_dataset_name:
                print(
                    f"Normalization key {requested_dataset_name!r} is not present in "
                    f"{statistics_path}; using its only entry {self.dataset_name!r}."
                )
        else:
            raise KeyError(
                f"Normalization key {requested_dataset_name!r} is missing from "
                f"{statistics_path}; available={list(self.stats_data)}"
            )

        dataset_stats = self.stats_data[self.dataset_name]
        (
            self.action_normalization_type,
            self.action_mask,
            self.action_low,
            self.action_high,
        ) = resolve_action_normalization(
            dataset_stats['action'],
            context=f"{statistics_path}:{self.dataset_name}.action",
        )

        task_suite_name = self.config.task_suite_name.lower()
        if "robotwin" in task_suite_name:
            robot_platform = "ALOHA"
        elif "libero" in task_suite_name:
            robot_platform = "LIBERO"
        else:
            robot_platform = None

        expected_normalization_type = None
        if robot_platform is not None:
            expected_normalization_type = get_action_normalization_type(
                model_name=getattr(config, "model_name", None),
                vla_name=getattr(config, "vla", None),
                model_family=getattr(config, "model_family", None),
                robot_platform=robot_platform,
            )

        model_config = getattr(self.module, "config", None)
        if model_config is None:
            wrapped_module = getattr(self.module, "_fsdp_wrapped_module", None)
            model_config = getattr(wrapped_module, "config", None)
        checkpoint_normalization_type = (
            getattr(model_config, "vla_action_normalization_type", None)
            if model_config is not None
            else None
        )
        ensure_action_normalization_compatible(
            self.action_normalization_type,
            expected_type=expected_normalization_type,
            checkpoint_type=checkpoint_normalization_type,
            context=f"{statistics_path}:{self.dataset_name}.action",
        )
        if model_config is not None:
            model_config.vla_action_normalization_type = self.action_normalization_type

        expected_action_dim = int(self.config.action_token_len)
        if self.action_mask.size != expected_action_dim:
            raise ValueError(
                f"Action statistics dim={self.action_mask.size} does not match "
                f"configured action dim={expected_action_dim}."
            )

        state_stats = dataset_stats['state']
        state_normalization_type = str(
            state_stats.get("normalization_type", "bounds_q99")
        )
        if state_normalization_type != "bounds_q99":
            raise ValueError(
                "State normalization must remain 'bounds_q99'; "
                f"got {state_normalization_type!r} in "
                f"{statistics_path}:{self.dataset_name}.state."
            )
        for key in ("mask", "q01", "q99"):
            if key not in state_stats:
                raise KeyError(
                    f"Missing {key!r} in {statistics_path}:{self.dataset_name}.state."
                )
        self.state_mask = np.asarray(state_stats['mask'], dtype=bool)
        self.state_min = np.asarray(state_stats['q01'], dtype=np.float32)
        self.state_max = np.asarray(state_stats['q99'], dtype=np.float32)
        if not (
            self.state_mask.ndim == self.state_min.ndim == self.state_max.ndim == 1
            and self.state_mask.shape == self.state_min.shape == self.state_max.shape
        ):
            raise ValueError(
                "State statistics mask/q01/q99 must be flat vectors with identical shapes; "
                f"got mask={self.state_mask.shape}, q01={self.state_min.shape}, "
                f"q99={self.state_max.shape}."
            )
        if not np.isfinite(self.state_min).all() or not np.isfinite(self.state_max).all():
            raise ValueError("State q01/q99 statistics contain non-finite values.")

        print(
            "Action normalization: "
            f"type={self.action_normalization_type}, "
            f"dim={self.action_mask.size}, "
            f"normalized_dims={int(self.action_mask.sum())}, "
            f"statistics_scope={dataset_stats['action'].get('statistics_scope', 'legacy')}"
        )

        self.vla_preprocess()

        if "robotwin" in self.config.task_suite_name:
            env_thread_workers = int(os.environ.get("ROBOTWIN_ENV_THREAD_WORKERS", "16"))
            if env_thread_workers <= 0:
                raise ValueError("ROBOTWIN_ENV_THREAD_WORKERS must be positive")
            self.env_thread_pool = ThreadPoolExecutor(max_workers=env_thread_workers)
            print(f"RoboTwin environment thread workers: {env_thread_workers}", flush=True)
            self.robotwin_version = self._detect_robotwin_version()
            self.robotwin_env_process_pool = None
            backend = os.environ.get("ROBOTWIN_ENV_BACKEND", "thread")
            if backend not in ("thread", "process"):
                raise ValueError("ROBOTWIN_ENV_BACKEND must be thread or process")
            if backend == "process":
                from .robotwin_process_env import RobotwinEnvProcessPool
                self.robotwin_env_process_pool = RobotwinEnvProcessPool(
                    env_thread_workers, RobotwinEnvWrapper,
                )
                task_config = self.config.get("twin2_task_config", "demo_randomized")
                config_path = Path(__file__).parents[2] / "utils/envs/robotwin2/task_config" / f"{task_config}.yml"
                with config_path.open() as handle:
                    self.robotwin_env_randomization = yaml.safe_load(handle).get("domain_randomization", {})

    def _init_action_policy(self):
        """Initialize only the selected policy's action decoder configuration."""
        raise NotImplementedError

    def _action_tail_tokens(self):
        """Return policy-specific input slots appended after the observation prompt."""
        raise NotImplementedError

    def _proprio_tokens(self, normalized_state):
        """Let a policy encode proprioception when its checkpoint supports it."""
        raise NotImplementedError

    def _detect_robotwin_version(self):
        """Detect which version of robotwin to use based on config"""
        if hasattr(self.config, 'robotwin_version'):
            return self.config.robotwin_version
        elif 'robotwin2' in self.config.task_suite_name:
            return "2.0"
        else:
            print("RobotWin 2.0 fully encompasses RobotWin 1.0, therefore we prioritize support for RobotWin 2.0")
            raise ValueError
    def vla_preprocess(self):
        return

    def _unnormalize_actions(self, normalized_actions):
        """Convert normalized policy outputs to environment actions."""
        normalized_actions = binarize_gripper_actions(normalized_actions)

        actions = unnormalize_action_array(
            normalized_actions,
            self.action_mask,
            self.action_low,
            self.action_high,
        ).astype(np.float32, copy=False)
        if not np.isfinite(actions).all():
            raise FloatingPointError("Action post-processing produced non-finite values.")
        return actions

    def _augment_step_data(self, step_data, inputs, task_descriptions):
        """Optional per-step rollout augmentation implemented by specialized rollouts."""
        return

    def _extra_history_keys(self):
        """Batch keys contributed by a specialized rollout implementation."""
        return ()

    def generate_sequences(self, prompts):
        batch_size = prompts.batch.batch_size[0]
        
        if prompts.meta_info.get('n_samples') is None:
            micro_batch_size = self.config.val_micro_batch_size if self.config.val_micro_batch_size is not None else 1
        else:
            micro_batch_size = self.config.get('micro_batch_size', batch_size)

        num_chunks = max(batch_size // micro_batch_size, 1)
        batch_prompts = prompts.chunk(chunks=num_chunks)
        outputs = []
        for p in batch_prompts:
            outputs.append(self._generate_minibatch(p))

        output = DataProto.concat(outputs)
        output = output.to("cpu")
        return output

    def process_input(self, inputs: list, task_descriptions: list):
        batch_size = len(inputs)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pad_id = self.processor.tokenizer.pad_token_id

        input_ids_list = []
        encoder_pixel_values_list = []
        image_grid_thw_list = []

        for i in range(batch_size):
            input_data = inputs[i]
            task_description = task_descriptions[i]
            is_robotwin = "robotwin" in self.config.task_suite_name.lower()

            images = []
            image = Image.fromarray(input_data["full_image"]).convert("RGB")
            if is_robotwin:
                image = prepare_robotwin_image(
                    image,
                    self.config.image_size,
                    center_crop=getattr(self.config, "center_crop", False),
                )
            elif getattr(self.config, "center_crop", False):
                image = center_crop_image(image)
            images.append(image)

            if getattr(self.config, "num_images_in_input", 1) > 1:
                if is_robotwin:
                    for key in input_data:
                        if "wrist" in key and isinstance(input_data[key], np.ndarray):
                            wrist_image = Image.fromarray(input_data[key]).convert("RGB")
                            wrist_image = prepare_robotwin_image(
                                wrist_image,
                                self.config.image_size,
                                center_crop=getattr(self.config, "center_crop", False),
                            )
                            images.append(wrist_image)
                else:  # Libero
                    if "wrist_image" in input_data:
                        wrist_image = Image.fromarray(input_data["wrist_image"]).convert("RGB")
                        if getattr(self.config, "center_crop", False):
                            wrist_image = center_crop_image(wrist_image)
                        images.append(wrist_image)

            state_tokens = ""
            if getattr(self.config, "use_proprio", False):
                state = input_data["state"]
                normalized_state = np.where(
                    self.state_mask,
                    np.clip(2 * (state - self.state_min) / (self.state_max - self.state_min + 1e-8) - 1, -1, 1),
                    state
                )
                state_tokens += self._proprio_tokens(normalized_state)


            prompt_content = []
            for image in images:
                prompt_content.append({"type": "image", "image": image})
            prompt_content.append({"type": "text", "text": task_description + state_tokens})

            messages = [
                {
                    "role": "user",
                    "content": prompt_content,
                }
            ]

            inputs_prepare = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt"
            )

            ids = inputs_prepare.input_ids[0].to(device)
            input_ids_list.append(ids)
            encoder_pixel_values_list.append(inputs_prepare.pixel_values.to(device))
            image_grid_thw_list.append(inputs_prepare.image_grid_thw[0].to(device))

        # --- Left-pad the image+text prefix to a uniform length BEFORE appending the action tail ---
        # This ensures every sample's prompt occupies the same positions, so the fixed tail
        # (action placeholders) always starts at the same offset in the batch tensor.
        max_prompt_len = max(ids.size(0) for ids in input_ids_list)
        max_prompt_len = max(max_prompt_len, self.config.max_prompt_length)

        tail_tokens = self._action_tail_tokens()
        tail_tensor = torch.tensor(tail_tokens, dtype=torch.long, device=device)
        tail_len = tail_tensor.size(0)
        total_len = max_prompt_len + tail_len

        batch_input_ids = torch.full((batch_size, total_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros(batch_size, total_len, device=device, dtype=torch.long)

        for i, ids in enumerate(input_ids_list):
            l = ids.size(0)
            # left-pad the prompt into [0 : max_prompt_len]
            batch_input_ids[i, max_prompt_len - l : max_prompt_len] = ids
            attention_mask[i, max_prompt_len - l : max_prompt_len] = 1
            # append tail (action placeholders) at fixed positions
            batch_input_ids[i, max_prompt_len:] = tail_tensor
            attention_mask[i, max_prompt_len:] = 1

        batch_pixel_values = torch.stack([px.to(torch.bfloat16) for px in encoder_pixel_values_list], dim=0)

        batchdata = {
            "input_ids": batch_input_ids,
            "pixel_values": batch_pixel_values,
            "attention_mask": attention_mask,
            "image_grid_thw": torch.stack([ig.to(device) for ig in image_grid_thw_list], dim=0),
        }

        return batchdata
        
    def _generate_minibatch(self, prompts):
        """Generate minibatch - routes to appropriate implementation based on task suite"""
        if "robotwin" in self.config.task_suite_name:
            return self._generate_minibatch_robotwin(prompts)
        else:
            return self._generate_minibatch_libero(prompts)
    
    def _generate_minibatch_robotwin(self, prompts):
        """Generate a RoboTwin minibatch and always release simulator resources."""
        was_training = self.module.training
        self.module.eval()
        env_wrappers = []
        try:
            return self._generate_minibatch_robotwin_impl(prompts, env_wrappers)
        finally:
            cleanup_timeout = float(os.environ.get("ROBOTWIN_CLEANUP_TIMEOUT_SECONDS", "30"))
            cleanup_futures = [self.env_thread_pool.submit(wrapper.close) for wrapper in env_wrappers]
            for future in cleanup_futures:
                try:
                    future.result(timeout=cleanup_timeout)
                except Exception as exc:
                    print(f"RoboTwin environment cleanup failed: {exc}", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _release_robotwin_host_memory()
            if was_training:
                self.module.train()

    def _generate_minibatch_robotwin_impl(self, prompts, env_wrappers):
        """RoboTwin rollout implementation; lifecycle is owned by the caller."""
        meta_info = prompts.meta_info
        timing_enabled = os.environ.get("ROBOTWIN_ROLLOUT_TIMING", "0") == "1"
        minibatch_started = time.monotonic()
        step_timeout = float(os.environ.get("ROBOTWIN_STEP_TIMEOUT_SECONDS", "120"))
        n_samples = meta_info.get('n_samples', 1)
        task_id = prompts.batch['task_id'].repeat_interleave(n_samples, dim=0)
        trial_id = prompts.batch['trial_id'].repeat_interleave(n_samples, dim=0)
        trial_seed = prompts.batch['trial_seed'].repeat_interleave(n_samples, dim=0)
        task_suite_name = np.repeat(prompts.non_tensor_batch['task_suite_name'], n_samples)
        max_steps = self.max_steps.get(self.config.task_suite_name, 800)
        batch_size = task_id.size(0)
        is_valid = meta_info.get('n_samples') is None
        should_save_video = is_valid and self.config.get("save_rollout_video", False)
        global_steps = meta_info.get('global_steps', 0) if is_valid else 0

        process_pool = self.robotwin_env_process_pool
        process_env_indices = set()
        if process_pool is not None:
            from .robotwin_process_env import select_process_envs
            process_env_indices = select_process_envs(
                trial_seed.reshape(-1).cpu().tolist(),
                process_pool.max_workers,
                self.robotwin_env_randomization,
            )
        
        # Create environment wrappers
        for idx in range(batch_size):
            task_name = task_suite_name[idx].removeprefix("robotwin_").removeprefix("robotwin2_")
            t_id = task_id[idx][0].item()
            tr_id = trial_id[idx][0].item()
            tr_seed = trial_seed[idx][0].item()
            
            if idx in process_env_indices:
                wrapper = process_pool.make_env(
                    idx, task_name, tr_id, tr_seed, self.config, version=self.robotwin_version,
                )
            else:
                wrapper = RobotwinEnvWrapper(task_name, tr_id, tr_seed, self.config, version=self.robotwin_version)
                if process_env_indices:
                    # Animated lights and stationary-path jitter both consume
                    # the parent's NumPy stream. Keep their transactions atomic.
                    wrapper.numpy_rng_lock = process_pool.rng_lock
            env_wrappers.append(wrapper)
        
        # Initialize environments in parallel
        init_started = time.monotonic()
        init_futures = []
        for wrapper in env_wrappers:
            future = self.env_thread_pool.submit(wrapper.initialize)
            init_futures.append(future)
        
        for future in as_completed(init_futures, timeout=360):
            try:
                future.result()
            except Exception as e:
                print(f"Environment initialization failed: {e}", flush=True)
                traceback.print_exc()
                raise
        if process_env_indices:
            # Environment setup used to seed the policy worker as a side effect.
            # Keep that state while the simulator and its first frame move out
            # of process. Animated-light episodes retain the shared-RNG path.
            last_env = env_wrappers[-1]
            np.random.set_state(last_env.numpy_rng_state)
            torch.manual_seed(last_env.trial_seed)
            torch.set_rng_state(torch.from_numpy(np.frombuffer(last_env.torch_rng_state, dtype=np.uint8).copy()))
        if timing_enabled:
            backend = "mixed" if 0 < len(process_env_indices) < batch_size else "process" if process_env_indices else "thread"
            print(
                f"[robotwin rollout] batch={batch_size} backend={backend} "
                f"process_envs={len(process_env_indices)} "
                f"init={time.monotonic() - init_started:.2f}s",
                flush=True,
            )
        
        # Collect initial observations
        inputs = []
        task_descriptions = []
        task_records = []
        valid_video = defaultdict(list)
        
        for idx, wrapper in enumerate(env_wrappers):
            try:
                obs = wrapper.get_obs()
                obs = encode_obs(obs)
                    
                task_description = wrapper.get_instruction()
                task_descriptions.append(task_description)
                inputs.append(self._obs_to_input(obs, is_robotwin=True, robotwin_version=wrapper.version))
                
                task_file_name = f"{wrapper.task_name}_trial_{wrapper.trial_id}_seed_{wrapper.trial_seed}"
                task_records.append({
                    "active": wrapper.active,
                    "complete": wrapper.complete,
                    "finish_step": wrapper.finish_step,
                    "task_file_name": task_file_name
                })
                
                if should_save_video:
                    img = obs['observation']['head_camera']['rgb']
                    valid_video[task_file_name].append(img)
                    
            except Exception as e:
                print(f"Failed to get initial observation: {e}", flush=True)
                traceback.print_exc()
                raise
        
        # Main rollout loop
        step = 0
        vla_history = []
        
        while step < max_steps:
            active_indices = [i for i, r in enumerate(task_records) if r['active']]
            
            current_inputs = inputs
            current_task_descriptions = task_descriptions
            
            # Get VLA actions
            vla_input = self.process_input(current_inputs, current_task_descriptions)
            vla_input.update(meta_info)
            
            model_started = time.monotonic()
            vla_output = self._generate_one_step(vla_input)
            model_seconds = time.monotonic() - model_started
            actions = vla_output["action"]
            
            step_data = {
                "responses": vla_output["responses"],
                "input_ids": vla_output["input_ids"],
                "attention_mask": vla_output["attention_mask"],
                "pixel_values": vla_output["pixel_values"],
                "action": actions,
                "old_log_probs": vla_output["old_log_probs"],
                "old_values": vla_output["old_values"],
                "step": step
            }
            if vla_output.get("old_per_token_log_probs") is not None:
                step_data["old_per_token_log_probs"] = vla_output["old_per_token_log_probs"]
            if "image_grid_thw" in vla_output:
                step_data["image_grid_thw"] = vla_output["image_grid_thw"]
            if vla_output.get("proprio") is not None:
                step_data["proprio"] = vla_output["proprio"]

            for policy_key in self._extra_history_keys():
                if policy_key in vla_output:
                    step_data[policy_key] = vla_output[policy_key]

            self._augment_step_data(step_data, current_inputs, current_task_descriptions)

            vla_history.append(step_data)
            
            # Execute actions in parallel
            env_step_started = time.monotonic()
            step_futures = []
            for idx in active_indices:
                future = self.env_thread_pool.submit(
                    env_wrappers[idx].step,
                    actions[idx]
                )
                step_futures.append((idx, future))
            
            # Collect results
            new_inputs = inputs.copy()
            for idx, future in step_futures:
                try:
                    obs, done = future.result(timeout=step_timeout)
                    if obs is not None:
                        obs = encode_obs(obs)
                        new_inputs[idx] = self._obs_to_input(obs, is_robotwin=True, robotwin_version=env_wrappers[idx].version)
                        
                    task_records[idx]['active'] = env_wrappers[idx].active
                    task_records[idx]['complete'] = env_wrappers[idx].complete
                    task_records[idx]['finish_step'] = env_wrappers[idx].finish_step
                    
                    if should_save_video and obs is not None:
                        img = obs['observation']['head_camera']['rgb']
                        valid_video[task_records[idx]['task_file_name']].append(img)
                        
                except Exception as exc:
                    print(f"RoboTwin step execution failed: {exc}", flush=True)
                    traceback.print_exc()
                    raise
            
            inputs = new_inputs
            if timing_enabled:
                print(
                    "[robotwin rollout] "
                    f"batch={batch_size} step={step}/{max_steps} active={len(active_indices)} "
                    f"model={model_seconds:.2f}s env={time.monotonic() - env_step_started:.2f}s "
                    f"elapsed={time.monotonic() - minibatch_started:.2f}s",
                    flush=True,
                )
            step += self.config.action_chunks_len
        
        # Save validation videos
        if should_save_video:
            for task_file, images in valid_video.items():
                complete = any(r['complete'] for r in task_records if r['task_file_name'] == task_file)
                save_rollout_video(
                    images,
                    self.config.experiment_name,
                    task_file,
                    global_steps,
                    complete
                )
        
        return self._prepare_output_batch(vla_history, task_records, batch_size)
    
    def _generate_minibatch_libero(self, prompts):
        """Generate minibatch for Libero using multiprocessing"""
        self.module.eval()
        meta_info = prompts.meta_info
        n_samples = meta_info.get('n_samples', 1)
        task_id = prompts.batch['task_id'].repeat_interleave(n_samples, dim=0)
        trial_id = prompts.batch['trial_id'].repeat_interleave(n_samples, dim=0)
        task_suite_name = np.repeat(prompts.non_tensor_batch['task_suite_name'], n_samples)
        max_steps = self.max_steps[self.config.task_suite_name]
        batch_size = task_id.size(0)
        is_valid = meta_info.get('n_samples') is None
        should_save_video = is_valid and self.config.get("save_rollout_video", False)
        global_steps = meta_info.get('global_steps', 0) if is_valid else 0
        
        processes = []
        input_queues = []
        output_queues = []
        mp_start_method = os.environ.get("LIBERO_MP_START_METHOD")
        mp_context = multiprocessing.get_context(mp_start_method) if mp_start_method else None

        for idx in range(batch_size):
            task_name = task_suite_name[idx]
            t_id = task_id[idx][0].item()
            tr_id = trial_id[idx][0].item()
            input_q = mp_context.Queue() if mp_context else Queue()
            output_q = mp_context.Queue() if mp_context else Queue()
            process_cls = mp_context.Process if mp_context else Process
            p = process_cls(
                target=env_worker,
                args=(task_name, t_id, tr_id, self.config, input_q, output_q, should_save_video, global_steps, max_steps)
            )
            p.start()
            processes.append(p)
            input_queues.append(input_q)
            output_queues.append(output_q)
        
        inputs = []
        task_descriptions = []
        task_records = []
        valid_video = defaultdict(list)
        
        for idx in range(batch_size):
            init_data = output_queues[idx].get(timeout=120)
            assert init_data['type'] == 'init'
            task_descriptions.append(init_data["task_description"])
            inputs.append(self._obs_to_input(init_data['obs'], is_robotwin=False))
            task_records.append({
                "active": init_data['active'],
                "complete": init_data['complete'],
                "finish_step": init_data['finish_step'],
                "task_file_name": init_data['task_file_name']
            })
            if should_save_video:
                valid_video[init_data['task_file_name']].extend(init_data['valid_images'])
        
        step = 0
        vla_history = []
        
        while step < max_steps:
            active_indices = [i for i, r in enumerate(task_records) if r['active']]
            
            current_inputs = inputs
            current_task_descriptions = task_descriptions

            vla_input = self.process_input(current_inputs, current_task_descriptions)
            vla_input.update(meta_info)

            vla_output = self._generate_one_step(vla_input)
            actions = vla_output["action"]
            
            step_data = {
                "responses": vla_output["responses"],
                "input_ids": vla_output["input_ids"],
                "attention_mask": vla_output["attention_mask"],
                "pixel_values": vla_output["pixel_values"],
                "action": actions,
                "old_log_probs": vla_output["old_log_probs"],
                "step": step,
                "old_values": vla_output["old_values"],
            }
            if vla_output.get("old_per_token_log_probs") is not None:
                step_data["old_per_token_log_probs"] = vla_output["old_per_token_log_probs"]
            if "image_grid_thw" in vla_output:
                step_data["image_grid_thw"] = vla_output["image_grid_thw"]

            for policy_key in self._extra_history_keys():
                if policy_key in vla_output:
                    step_data[policy_key] = vla_output[policy_key]

            self._augment_step_data(step_data, current_inputs, current_task_descriptions)

            vla_history.append(step_data)
            
            for idx in active_indices:
                input_queues[idx].put(actions[idx])
            
            new_inputs = inputs.copy()
            for idx in active_indices:
                result = output_queues[idx].get(timeout=30)
                assert result['type'] == 'step'
                new_inputs[idx] = self._obs_to_input(result['obs'], is_robotwin=False)
                task_records[idx]['active'] = result['active']
                task_records[idx]['complete'] = result['complete']
                task_records[idx]['finish_step'] = result['finish_step']
                if should_save_video:
                    valid_video[task_records[idx]['task_file_name']].extend(result['valid_images'])
            
            inputs = new_inputs
            step += self.config.action_chunks_len
        
        if self.config.bootstrap != 'none':
            vla_input = self.process_input(inputs, task_descriptions)
            vla_input.update(meta_info)
            vla_output = self._generate_one_step(vla_input)
            step_data = {
                "old_values": vla_output["old_values"],
            }
            vla_history.append(step_data)
        
        for q in input_queues:
            q.put(None)
        for p in processes:
            p.join(timeout=20)
            if p.is_alive():
                p.terminate()
        
        torch.cuda.empty_cache()
        
        if should_save_video:
            for task_file, images in valid_video.items():
                complete = any(r['complete'] for r in task_records if r['task_file_name'] == task_file)
                save_rollout_video(
                    images,
                    self.config.experiment_name,
                    task_file,
                    global_steps,
                    complete
                )
        
        self.module.train()

        output = self._prepare_output_batch(vla_history, task_records, batch_size)
        return output
    
    def _prepare_output_batch(self, vla_history, task_records, batch_size):
        """Prepare the output batch from VLA history.
        When bootstrap != 'none', the last entry in vla_history only has 'old_values' (bootstrap value),
        so we use vla_history[:-1] for other keys and full vla_history for old_values.
        """
        batch = {
            'responses': [],
            'input_ids': [],
            'attention_mask': [],
            'pixel_values': [],
            'old_log_probs': [],
            'old_values': [],
        }
        
        key_names = ["responses", "input_ids", "attention_mask", "pixel_values", "old_log_probs", "old_values"]
        history_main = vla_history[:-1] if getattr(self.config, 'bootstrap', 'none') != 'none' and len(vla_history) > 1 else vla_history
        history_values = vla_history

        if len(history_main) > 0 and "image_grid_thw" in history_main[0]:
            batch["image_grid_thw"] = []
            key_names.append("image_grid_thw")

        if len(history_main) > 0 and "old_per_token_log_probs" in history_main[0]:
            batch["old_per_token_log_probs"] = []
            key_names.append("old_per_token_log_probs")

        if len(history_main) > 0:
            for extra_key in self._extra_history_keys():
                if extra_key in history_main[0]:
                    batch[extra_key] = []
                    key_names.append(extra_key)

        for k in key_names:
            hist = history_values if k == 'old_values' else history_main
            for h in hist:
                batch[k].append(h[k])

        for k, v in batch.items():
            batch[k] = torch.stack(v, dim=1)
        
        batch["complete"] = torch.tensor([bool(k["complete"]) for k in task_records], dtype=torch.bool, device=batch['responses'].device)
        batch["finish_step"] = torch.tensor([k["finish_step"] for k in task_records], dtype=torch.int64, device=batch['responses'].device)
        
        output_batch = TensorDict(batch, batch_size=batch_size)
        return DataProto(batch=output_batch)
    


    def _obs_to_input(self, obs, is_robotwin=False, robotwin_version="1.0"):
        """Convert observation to model input format"""
        if not is_robotwin:
            # Libero
            state = np.concatenate([
                obs["robot0_eef_pos"],
                quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"][:1]
            ])

            if self.config.num_images_in_input > 1:
                return {
                    "full_image": get_libero_image(obs, self.config.image_size),
                    "wrist_image": get_libero_wrist_image(obs, self.config.image_size),
                    "state": state
                }
            else:
                return {
                    "full_image": get_libero_image(obs, self.config.image_size),
                    "state": state
                }
        else:
            # Robotwin
            if robotwin_version == "1.0":
                state = obs['joint_action']
                state[6] /= 0.045
                state[13] /= 0.045
            else:  # 2.0
                state = obs['joint_action']['vector']

            if self.config.num_images_in_input == 3:
                return {
                    "full_image": obs['observation']['head_camera']['rgb'],
                    "left_wrist": obs['observation']['left_camera']['rgb'],
                    "right_wrist": obs['observation']['right_camera']['rgb'],
                    "state": state
                }
            else:
                return {
                    "full_image": obs['observation']['head_camera']['rgb'],
                    "state": state
                }

    def __del__(self):
        """Cleanup resources on deletion"""
        if getattr(self, "robotwin_env_process_pool", None) is not None:
            self.robotwin_env_process_pool.close()
        if hasattr(self, 'env_thread_pool'):
            self.env_thread_pool.shutdown(wait=False)


class RobHFRollout(RobotHFRolloutBase):
    """Discrete OFT policy over the shared robot environment rollout."""

    # Must match the actor's action_logprob_dtype: the old log-prob recorded
    # here is replayed against the actor's current log-prob in the PPO ratio.
    # Explicit dtype also stops bf16 autocast from silently promoting
    # log_softmax to float32 while the actor computes it outside autocast.
    action_logprob_dtype = torch.bfloat16

    def _init_action_policy(self):
        """Configure discrete OFT action tokens without loading a Flow decoder."""
        if getattr(self.config, "action_mode", "oft") != "oft":
            raise ValueError("RobHFRollout only supports OFT actions.")
        self.action_tokenizer = ActionTokenizer(
            self.processor.tokenizer, need_to_sub=self.config.need_to_sub)
        self.action_0_id = self.processor.tokenizer.vocab.get("<action_0>")

    def _action_tail_tokens(self):
        """Append OFT action placeholders after the observation prompt."""
        action_count = self.config.action_chunks_len * self.config.action_token_len
        return [self.action_0_id] * action_count

    def _proprio_tokens(self, normalized_state):
        """Encode OFT state values with its trained discrete action vocabulary."""
        return self.action_tokenizer(normalized_state)

    @torch.no_grad()
    def _generate_one_step(self, prompts: dict):
        """Generate one step of actions"""
        if self.config.vla == "qwen-oft":
            return self._generate_one_step_action_only_oft(prompts)
        else:
            raise ValueError(f"Unknown VLA type: {self.config.vla}")


    def _action_logits_to_outputs(self, action_logits, do_sample, temperature):
        action_logits_last256 = action_logits[..., self.action_0_id:self.action_0_id + 256]
        if not torch.isfinite(action_logits_last256).all():
            min_val = torch.finfo(action_logits_last256.dtype).min
            print(
                "[rob_rollout] Warning: non-finite values detected in action_logits_last256; "
                "replacing nan/inf with dtype min."
            )
            action_logits_last256 = torch.nan_to_num(
                action_logits_last256,
                nan=min_val,
                posinf=min_val,
                neginf=min_val,
            )

        if do_sample:
            scaled_logits = action_logits_last256 / temperature
            probs = torch.softmax(scaled_logits, dim=-1)
            sampled_indices = torch.multinomial(probs.view(-1, probs.shape[-1]), num_samples=1).squeeze(-1)
            response = (sampled_indices + self.action_0_id).view(action_logits.shape[0], -1)
            logprobs_tensor = F.log_softmax(
                scaled_logits, dim=-1, dtype=self.action_logprob_dtype
            )
        else:
            response = action_logits_last256.argmax(dim=-1) + self.action_0_id
            logprobs_tensor = F.log_softmax(
                action_logits_last256, dim=-1, dtype=self.action_logprob_dtype
            )

        idxes = response.unsqueeze(-1) - self.action_0_id
        per_token_logprobs = torch.gather(logprobs_tensor, 2, idxes).squeeze(-1).float()
        logprobs = per_token_logprobs.sum(dim=-1)

        normalized_actions = self.action_tokenizer.decode_token_ids_to_actions(
            response.cpu().numpy()
        ).reshape(-1, self.config.action_chunks_len, self.config.action_token_len)
        actions = self._unnormalize_actions(normalized_actions)
        return response, logprobs, per_token_logprobs, actions


    def _generate_one_step_action_only_oft(self, prompts: dict):
        """Generate one step for OFT models."""
        idx = prompts['input_ids']
        attention_mask = prompts['attention_mask']
        pixel_values = prompts["pixel_values"]
        image_grid_thw = prompts.get("image_grid_thw")

        do_sample = prompts.get('do_sample', self.config.do_sample)
        temperature = prompts.get('temperature', self.config.temperature)
        action_token_num = self.config.action_chunks_len * self.config.action_token_len

        param_ctx = contextlib.nullcontext()
        if isinstance(self.module, FSDP):
            param_ctx = FSDP.summon_full_params(self.module, writeback=False, recurse=False)

        with param_ctx:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = self.module.model(
                    input_ids=idx,
                    pixel_values=pixel_values,
                    attention_mask=attention_mask,
                    image_grid_thw=image_grid_thw,
                    return_dict=True,
                    action_length=action_token_num,
                    use_cache=False,
                    attn_mode=self.config.attn_mode,
                )
                hidden_states = outputs.last_hidden_state

                if self.config.value_choice == 'action_mean':
                    value_hidden_states = hidden_states[:, -action_token_num:, :].mean(dim=1)
                elif self.config.value_choice == 'prompt_last':
                    value_hidden_states = hidden_states[:, -(action_token_num + 1), :]
                else:
                    raise ValueError(f"{self.config.value_choice} is not supported for action-only rollout.")

                values = self.module.value_head(value_hidden_states).squeeze(-1)
                action_logits = self.module.lm_head(hidden_states[:, -action_token_num:, :])
                response, logprobs, per_token_logprobs, actions = self._action_logits_to_outputs(
                    action_logits, do_sample=do_sample, temperature=temperature
                )

        batch = {
            'responses': response,
            'input_ids': idx,
            'attention_mask': attention_mask,
            "pixel_values": pixel_values,
            "action": actions,
            "old_log_probs": logprobs,
            "old_values": values,
        }
        if not prompts.get("validate", False):
            batch["old_per_token_log_probs"] = per_token_logprobs
        batch["image_grid_thw"] = image_grid_thw

        return batch


class FlowHFRollout(RobotHFRolloutBase):
    """Sample continuous Flow actions over the shared robot rollout transport."""

    def _init_action_policy(self):
        """Configure Flow sampling."""
        if not is_flow_action_mode(self.config.action_mode):
            raise ValueError("FlowHFRollout requires action_mode='flow'.")
        task_suite = self.config.task_suite_name.lower()
        if not any(platform in task_suite for platform in ("libero", "robotwin2")):
            raise ValueError("Flow RL supports LIBERO and RoboTwin 2.0 tasks.")
        if getattr(self.config, "use_proprio", False):
            raise ValueError("Flow checkpoints do not use tokenized proprioception.")
        self.flow_runtime = FlowRuntimeConfig.from_config(self.config)
        self.flow_eval_num_steps = int(getattr(self.config, "flow_eval_num_steps", 5))
        if self.flow_eval_num_steps <= 0:
            raise ValueError("flow_eval_num_steps must be positive.")
        self.flow_sde_steps = int(getattr(self.config, "flow_sde_steps", 1))
        if self.flow_sde_steps not in self.supported_flow_sde_steps:
            raise ValueError(
                f"flow_sde_steps must be one of {self.supported_flow_sde_steps}, got {self.flow_sde_steps}."
            )

    def _action_tail_tokens(self):
        """Flow actions use their decoder directly and append no prompt slots."""
        return []

    supported_flow_sde_steps = (1, 2)

    def _extra_history_keys(self):
        """Store the sampled transitions required for on-policy probability replay.

        The second-transition fields exist only with flow_sde_steps=2; absent keys are skipped.
        """
        return ("flow_x_t", "flow_x_next", "flow_denoise_index",
                "flow_transition_mean", "flow_transition_std",
                "flow_second_x_t", "flow_second_x_next", "flow_second_denoise_index",
                "flow_second_log_probs", "flow_second_transition_mean",
                "flow_second_transition_std")

    @torch.no_grad()
    def _generate_one_step(self, prompts: dict):
        """Generate a shared prefix, then sample the selected Flow decoder."""
        from verl.utils.vla_utils.flow_matching import sample_flow_policy
        from verl.utils.vla_utils.qwen_flow import (
            build_qwen_flow_condition,
            build_qwen_flow_velocity,
        )

        idx = prompts["input_ids"]
        attention_mask = prompts["attention_mask"]
        pixel_values = prompts["pixel_values"]
        image_grid_thw = prompts["image_grid_thw"]
        is_eval = prompts.get("validate", False) or not prompts.get(
            "do_sample", self.config.do_sample
        )
        mode = "eval" if is_eval else "train"

        param_ctx = contextlib.nullcontext()
        policy_module = self.module
        if isinstance(self.module, FSDP):
            # Root projections stay resident for the whole denoising chain;
            # nested backbone wrappers retain their own sharding schedule.
            param_ctx = FSDP.summon_full_params(
                self.module, writeback=False, recurse=False
            )
            policy_module = self.module._fsdp_wrapped_module

        with param_ctx:
            with torch.autocast(device_type=idx.device.type, dtype=torch.bfloat16, enabled=idx.is_cuda):
                features, condition_mask, value_hidden = build_qwen_flow_condition(
                    policy_module,
                    input_ids=idx,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    value_choice=self.config.value_choice,
                    attn_mode=self.config.attn_mode,
                )
                condition_states = features.condition_states
                # OPD transports zero placeholders but never evaluates a critic.
                values = (torch.zeros(value_hidden.shape[0], device=value_hidden.device)
                          if getattr(self, "policy_only", False)
                          else policy_module.value_head(value_hidden).squeeze(-1).float())
                sample = sample_flow_policy(
                    build_qwen_flow_velocity(policy_module, features),
                    condition_states,
                    condition_mask,
                    self.flow_runtime,
                    mode=mode,
                    eval_num_steps=(
                        self.flow_eval_num_steps
                        if mode == "eval"
                        else None
                    ),
                    num_sde_steps=self.flow_sde_steps,
                )

        normalized_actions = sample.actions.cpu().numpy().copy()
        expected_action_dim = int(self.config.action_token_len)
        if normalized_actions.shape[-1] != expected_action_dim:
            raise ValueError(
                f"Flow actions must have D={expected_action_dim}, "
                f"got {normalized_actions.shape[-1]}."
            )
        actions = self._unnormalize_actions(normalized_actions)

        batch = {
            "responses": sample.actions.reshape(sample.actions.shape[0], -1),
            "input_ids": idx,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "action": actions,
            "old_log_probs": sample.old_log_probs,
            "old_values": values,
        }
        if sample.old_per_token_log_probs is not None:
            batch["old_per_token_log_probs"] = sample.old_per_token_log_probs
        if sample.flow_x_t is not None:
            batch.update(
                {
                    "flow_x_t": sample.flow_x_t,
                    "flow_x_next": sample.flow_x_next,
                    "flow_denoise_index": sample.denoise_index,
                    "flow_transition_mean": sample.transition_mean,
                    "flow_transition_std": sample.transition_std,
                }
            )
        if sample.second_x_t is not None:
            batch.update(
                {
                    "flow_second_x_t": sample.second_x_t,
                    "flow_second_x_next": sample.second_x_next,
                    "flow_second_denoise_index": sample.second_denoise_index,
                    "flow_second_log_probs": sample.second_per_token_log_probs,
                    "flow_second_transition_mean": sample.second_transition_mean,
                    "flow_second_transition_std": sample.second_transition_std,
                }
            )
        return batch
