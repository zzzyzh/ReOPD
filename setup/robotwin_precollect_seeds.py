#!/usr/bin/env python3
"""Collect and audit RoboTwin 2.0 success seeds for RL rollouts.

The parent process owns all JSON reads and writes.  Simulator imports happen
only inside GPU-pinned worker processes so CUDA is never initialized before a
worker has selected its device.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import gc
import importlib
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
import traceback
import types
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import yaml
from tqdm import tqdm
from robotwin_seed_validation import InvalidObservationError, scene_signature, scenes_match, validate_rgb


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
ROBOTWIN_ROOT = REPO_ROOT / "verl" / "utils" / "envs" / "robotwin2"
SEED_DIR = ROBOTWIN_ROOT / "seeds"
TASK_CONFIG_NAME = "demo_randomized"
CUROBO_FUSED_LBFGS = "0"

SUPPORTED_TASKS = [
    "lift_pot",
    "beat_block_hammer",
    "pick_dual_bottles",
    "place_phone_stand",
    "move_can_pot",
    "place_a2b_left",
    "place_empty_cup",
    "handover_mic",
    "handover_block",
    "stack_bowls_two",
    "blocks_ranking_rgb",
    "put_bottles_dustbin",
]


@dataclass(frozen=True)
class SplitConfig:
    seed_start: int
    seed_end: int
    target_count: int


SPLIT_CONFIGS = {
    "train": SplitConfig(100_000, 200_000, 1_000),
    # Candidate ranges and targets from the reference collection commands.
    "eval": SplitConfig(100_000_000, 100_100_000, 160),
}

SEED_LIST_FIELDS = (
    "success_seeds",
    "setup_demo_fail_seeds",
    "play_once_fail_seeds",
    "not_success_seeds",
)


@dataclass(frozen=True)
class SeedCheck:
    seed: int
    valid: bool
    phase: str
    reason: str
    elapsed_seconds: float
    scene: dict[str, Any] | None = None
    images: dict[str, Any] | None = None


@dataclass(frozen=True)
class TaskSummary:
    task_name: str
    original_count: int
    final_count: int
    checked_count: int
    new_count: int
    rejected_count: int
    skipped: bool = False


_WORKER_TASK_CLASS: type | None = None
_WORKER_TASK_NAME: str | None = None
_WORKER_BASE_ARGS: dict[str, Any] | None = None
_WORKER_DEBUG_TRACEBACKS = False
_WORKER_RL_WRAPPER = None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        nargs="+",
        required=True,
        choices=[*SUPPORTED_TASKS, "all"],
        help="Task names to process, or 'all'.",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=0,
        help="Number of visible GPUs to use; 0 uses every visible GPU (default: 0).",
    )
    parser.add_argument(
        "--workers-per-gpu",
        type=int,
        default=2,
        help="Workers per GPU in each of the separate RL/expert pools (default: 2).",
    )
    parser.add_argument(
        "--data-split",
        choices=tuple(SPLIT_CONFIGS),
        default="train",
        help="Seed split to process (default: train).",
    )
    parser.add_argument(
        "--seed-dir", type=Path, default=None,
        help="Read/write a separate seed directory, for staged audit and recollection.",
    )
    parser.add_argument("--robotwin-root", type=Path, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--repair", action="store_true",
        help="Recheck all existing seeds, replace rejected seeds, and publish only a complete verified list.",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help=(
            "Read-only audit of every stored success seed using the reference "
            "setup_demo and full expert trajectory checks."
        ),
    )
    mode.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Back up the split JSON and recollect selected tasks from scratch "
            "while preserving unselected tasks."
        ),
    )
    parser.add_argument(
        "--debug-tracebacks",
        action="store_true",
        help="Print worker tracebacks for rejected seeds.",
    )
    parser.add_argument("--report-file", type=Path,
                        help="Append each seed check, including failure reasons and scene/image evidence, as JSONL.")
    parser.add_argument("--resume-report", action="store_true",
                        help="Reuse completed checks from --report-file after an interrupted run with unchanged inputs.")
    parser.add_argument(
        "--check-limit",
        type=int,
        default=0,
        help="Audit at most this many stored success seeds per task; 0 checks all.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved work without launching environments or changing JSON.",
    )
    return parser.parse_args(argv)


def normalize_tasks(tasks: Sequence[str]) -> list[str]:
    if "all" in tasks:
        return SUPPORTED_TASKS.copy()
    return list(dict.fromkeys(tasks))


def seed_json_path(data_split: str, seed_dir: Path | None = None) -> Path:
    return (SEED_DIR if seed_dir is None else seed_dir) / f"robotwin2_{data_split}_seeds.json"


def validate_static_inputs(args: argparse.Namespace, tasks: Sequence[str]) -> None:
    if args.num_gpus < 0:
        raise ValueError("--num-gpus must be non-negative")
    if args.workers_per_gpu <= 0:
        raise ValueError("--workers-per-gpu must be positive")
    if args.check_limit < 0:
        raise ValueError("--check-limit must be non-negative")
    if args.check_limit and not args.check:
        raise ValueError("--check-limit requires --check")
    if args.resume_report and (args.report_file is None or not args.report_file.is_file()):
        raise ValueError("--resume-report requires an existing --report-file")
    if not ROBOTWIN_ROOT.is_dir():
        raise FileNotFoundError(f"Embedded RoboTwin root is missing: {ROBOTWIN_ROOT}")
    required = [
        ROBOTWIN_ROOT / "task_config" / f"{TASK_CONFIG_NAME}.yml",
        ROBOTWIN_ROOT / "task_config" / "_embodiment_config.yml",
        ROBOTWIN_ROOT / "task_config" / "_camera_config.yml",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    missing.extend(
        str(ROBOTWIN_ROOT / "envs" / f"{task}.py")
        for task in tasks
        if not (ROBOTWIN_ROOT / "envs" / f"{task}.py").is_file()
    )
    if missing:
        raise FileNotFoundError("Missing RoboTwin inputs: " + ", ".join(missing))


def _parse_visible_devices(value: str) -> list[str]:
    return [
        item.strip()
        for item in value.split(",")
        if item.strip() and item.strip().lower() not in {"-1", "none"}
    ]


def detect_available_gpus() -> list[str]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        return _parse_visible_devices(visible)

    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        devices = [line.strip() for line in output.splitlines() if line.strip()]
        if devices:
            return devices
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass

    # Discover CUDA devices through PyTorch when nvidia-smi is unavailable.
    try:
        import torch

        return [str(index) for index in range(torch.cuda.device_count())]
    except Exception:
        return []


def select_gpus(available: Sequence[str], requested_count: int) -> list[str]:
    if not available:
        raise RuntimeError(
            "No visible GPUs found; set CUDA_VISIBLE_DEVICES or verify nvidia-smi "
            "inside the reopd environment."
        )
    if requested_count == 0:
        return list(available)
    if requested_count > len(available):
        print(
            f"Requested {requested_count} GPUs but only {len(available)} are visible; "
            "using all visible GPUs.",
            flush=True,
        )
    return list(available[:requested_count])


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.load(handle.read(), Loader=yaml.FullLoader)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def build_task_args(task_name: str) -> dict[str, Any]:
    args = load_yaml(ROBOTWIN_ROOT / "task_config" / f"{TASK_CONFIG_NAME}.yml")
    args["task_name"] = task_name
    args["task_config"] = TASK_CONFIG_NAME
    args["ckpt_setting"] = TASK_CONFIG_NAME

    embodiment = args.get("embodiment")
    if not isinstance(embodiment, list) or len(embodiment) not in {1, 3}:
        raise ValueError(f"Unsupported embodiment specification: {embodiment!r}")
    embodiment_map = load_yaml(
        ROBOTWIN_ROOT / "task_config" / "_embodiment_config.yml"
    )

    def embodiment_path(name: str) -> str:
        try:
            path = embodiment_map[name]["file_path"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Unknown RoboTwin embodiment: {name}") from exc
        if not path:
            raise ValueError(f"Missing RoboTwin embodiment path: {name}")
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = ROBOTWIN_ROOT / candidate
        return str(candidate.resolve())

    args["left_robot_file"] = embodiment_path(embodiment[0])
    args["right_robot_file"] = embodiment_path(
        embodiment[0] if len(embodiment) == 1 else embodiment[1]
    )
    args["dual_arm_embodied"] = len(embodiment) == 1
    if len(embodiment) == 3:
        args["embodiment_dis"] = embodiment[2]
    args["left_embodiment_config"] = load_yaml(
        Path(args["left_robot_file"]) / "config.yml"
    )
    args["right_embodiment_config"] = load_yaml(
        Path(args["right_robot_file"]) / "config.yml"
    )

    camera_map = load_yaml(ROBOTWIN_ROOT / "task_config" / "_camera_config.yml")
    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = camera_map[head_camera_type]["h"]
    args["head_camera_w"] = camera_map[head_camera_type]["w"]

    args["render_freq"] = 0
    args["eval_mode"] = True
    args["eval_video_log"] = False
    args["instruction_type"] = "unseen"
    return args


def configure_worker_runtime(robotwin_root: Path) -> None:
    root = robotwin_root.resolve()
    os.chdir(root)
    for path in (
        root,
        root / "script",
        root / "description" / "utils",
        REPO_ROOT,
        REPO_ROOT / "transformers",
    ):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)


def load_curobo_robot_modules(robotwin_root: Path) -> None:
    """Activate the Curobo robot implementation in this worker process only."""
    envs_package = importlib.import_module("envs")
    robot_dir = robotwin_root / "envs" / "robot"

    robot_package = types.ModuleType("envs.robot")
    robot_package.__file__ = str(robot_dir / "__init__.py")
    robot_package.__package__ = "envs.robot"
    robot_package.__path__ = [str(robot_dir)]
    sys.modules["envs.robot"] = robot_package
    setattr(envs_package, "robot", robot_package)

    def load_module(module_name: str, path: Path) -> Any:
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {module_name} from {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module

    planner_module = load_module(
        "envs.robot.planner",
        robot_dir / "planner_curobo.py",
    )
    setattr(robot_package, "planner", planner_module)
    robot_module = load_module(
        "envs.robot.robot",
        robot_dir / "robot_curobo.py",
    )
    setattr(robot_package, "robot", robot_module)

    for module in (planner_module, robot_module):
        public_names = getattr(module, "__all__", None)
        if public_names is None:
            public_names = [name for name in vars(module) if not name.startswith("_")]
        for name in public_names:
            setattr(robot_package, name, getattr(module, name))


def initialize_seed_worker(
    robotwin_root: Path,
    task_name: str,
    base_args: dict[str, Any],
    gpu_id: str,
    debug_tracebacks: bool,
    backend: str = "expert",
) -> None:
    global _WORKER_TASK_CLASS
    global _WORKER_TASK_NAME
    global _WORKER_BASE_ARGS
    global _WORKER_DEBUG_TRACEBACKS
    global _WORKER_RL_WRAPPER

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    # Use the compatibility path validated for the current Hopper/Blackwell environment.
    os.environ["ROBOTWIN_CUROBO_LBFGS"] = CUROBO_FUSED_LBFGS
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["USE_TF"] = os.environ["USE_FLAX"] = "0"
    os.environ.setdefault("VK_ICD_FILENAMES", str(REPO_ROOT / "setup/nvidia_vulkan_icd.json"))
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(REPO_ROOT / "setup/nvidia_egl_vendor.json"))
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    sys.dont_write_bytecode = True
    configure_worker_runtime(robotwin_root)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable in worker bound to GPU {gpu_id}")
    torch.cuda.set_device(0)
    import sapien  # noqa: F401  # Imported after GPU binding by design.
    from verl.workers.rollout.rob_rollout import RobotwinEnvWrapper, _install_robotwin_renderer_reuse
    _install_robotwin_renderer_reuse()
    if backend == "expert":
        load_curobo_robot_modules(robotwin_root)
    else:
        if robotwin_root.resolve() != (REPO_ROOT / "verl/utils/envs/robotwin2").resolve():
            raise ValueError("RL validation must use this repository's actual RoboTwin runtime")
        _WORKER_RL_WRAPPER = RobotwinEnvWrapper
    module = importlib.import_module(f"envs.{task_name}")
    try:
        _WORKER_TASK_CLASS = getattr(module, task_name)
    except AttributeError as exc:
        raise RuntimeError(f"No RoboTwin task class envs.{task_name}.{task_name}") from exc
    _WORKER_TASK_NAME = task_name
    _WORKER_BASE_ARGS = base_args
    _WORKER_DEBUG_TRACEBACKS = debug_tracebacks


def check_rl_seed_in_worker(seed: int) -> SeedCheck:
    import numpy as np
    import torch
    from omegaconf import OmegaConf

    config = OmegaConf.create({"twin2_task_config": TASK_CONFIG_NAME,
                               "action_chunks_len": 25, "action_token_len": 14})
    wrapper = _WORKER_RL_WRAPPER(_WORKER_TASK_NAME, seed, seed, config, version="2.0")
    started = time.perf_counter()
    phase = "rl_initialize"
    try:
        wrapper.initialize()
        scene = scene_signature(wrapper.env)
        phase = "rl_get_obs"
        obs = wrapper.get_obs()
        images = {"initial": validate_rgb(obs)}
        phase = "rl_step"
        action = np.repeat(np.asarray(obs["joint_action"]["vector"])[None], 25, axis=0)
        obs, _ = wrapper.step(action)
        images["after_step"] = validate_rgb(obs)
        return SeedCheck(seed, True, "rl_ok", "RL initialization, RGB and action chunk passed",
                         time.perf_counter() - started, scene, images)
    except Exception as exc:
        if type(exc).__name__ != "UnStableError" and not isinstance(exc, InvalidObservationError):
            raise RuntimeError(f"RL infrastructure failure: task={_WORKER_TASK_NAME} seed={seed} phase={phase}") from exc
        return SeedCheck(seed, False, phase, f"{type(exc).__name__}: {exc}", time.perf_counter() - started)
    finally:
        wrapper.close()
        del wrapper
        gc.collect()
        torch.cuda.empty_cache()


def close_env_safely(task_env: Any) -> None:
    if task_env is None:
        return
    try:
        task_env.close_env(clear_cache=True)
    except Exception:
        try:
            task_env.close()
        except Exception:
            pass


def check_seed_in_worker(seed: int) -> SeedCheck:
    if (
        _WORKER_TASK_CLASS is None
        or _WORKER_TASK_NAME is None
        or _WORKER_BASE_ARGS is None
    ):
        raise RuntimeError("RoboTwin seed worker was not initialized")

    task_env = None
    phase = "create_env"
    started_at = time.perf_counter()
    try:
        task_env = _WORKER_TASK_CLASS()
        task_args = copy.deepcopy(_WORKER_BASE_ARGS)
        phase = "setup_demo"
        task_env.setup_demo(now_ep_num=seed, seed=seed, is_test=True, **task_args)
        scene = scene_signature(task_env)

        phase = "play_once"
        task_env.play_once()

        phase = "expert"
        plan_success = bool(task_env.plan_success)
        task_success = bool(task_env.check_success()) if plan_success else None
        if not (plan_success and task_success):
            return SeedCheck(
                seed=seed,
                valid=False,
                phase=phase,
                reason=f"plan_success={plan_success}, task_success={task_success}",
                elapsed_seconds=time.perf_counter() - started_at,
            )
        return SeedCheck(
            seed=seed,
            valid=True,
            phase="ok",
            reason="reference setup_demo and expert checks passed",
            elapsed_seconds=time.perf_counter() - started_at,
            scene=scene,
        )
    except Exception as exc:
        if type(exc).__name__ != "UnStableError" and not (
            phase == "play_once" and (
                isinstance(exc, (IndexError, ValueError))
                or (isinstance(exc, AssertionError) and str(exc) == "target_pose cannot be None for move action.")
            )
        ):
            raise RuntimeError(f"Expert infrastructure failure: task={_WORKER_TASK_NAME} seed={seed} phase={phase}") from exc
        if _WORKER_DEBUG_TRACEBACKS:
            traceback.print_exc()
        return SeedCheck(
            seed=seed,
            valid=False,
            phase=phase,
            reason=f"{type(exc).__name__}: {exc}",
            elapsed_seconds=time.perf_counter() - started_at,
        )
    finally:
        close_env_safely(task_env)
        task_env = None
        gc.collect()
        import torch
        torch.cuda.empty_cache()


class MultiGpuSeedChecker:
    """Independent persistent RL and expert process pools on each GPU."""

    def __init__(
        self,
        gpu_ids: Sequence[str],
        workers_per_gpu: int,
        task_name: str,
        base_args: dict[str, Any],
        debug_tracebacks: bool,
        report_file: Path | None = None,
        resume_report: bool = False,
    ) -> None:
        self.gpu_ids = list(gpu_ids)
        self.workers_per_gpu = workers_per_gpu
        self.task_name = task_name
        self.base_args = base_args
        self.debug_tracebacks = debug_tracebacks
        self.report_file = report_file
        self.executors: list[concurrent.futures.ProcessPoolExecutor] = []
        self.rl_executors: list[concurrent.futures.ProcessPoolExecutor] = []
        self.verified_scenes = {}
        self.cached_checks = {}
        if resume_report:
            for line in report_file.read_text().splitlines():
                row = json.loads(line)
                if row.get("task") == task_name and "round" not in row:
                    self.cached_checks[row["seed"]] = SeedCheck(
                        **{key: value for key, value in row.items() if key != "task"})

    @property
    def capacity(self) -> int:
        return len(self.gpu_ids) * self.workers_per_gpu

    def __enter__(self) -> "MultiGpuSeedChecker":
        context = multiprocessing.get_context("spawn")
        for backend, executors in (("rl", self.rl_executors), ("expert", self.executors)):
            for gpu_id in self.gpu_ids:
                executors.append(
                    concurrent.futures.ProcessPoolExecutor(
                        max_workers=self.workers_per_gpu,
                        mp_context=context,
                        initializer=initialize_seed_worker,
                        initargs=(ROBOTWIN_ROOT, self.task_name, self.base_args, gpu_id,
                                  self.debug_tracebacks, backend),
                    )
                )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for executor in self.executors + self.rl_executors:
            if exc_type is not None:
                for process in list((executor._processes or {}).values()):
                    process.terminate()
            executor.shutdown(wait=True, cancel_futures=True)
        self.executors.clear()
        self.rl_executors.clear()

    def check(
        self, seeds: Sequence[int], on_result: Callable[[SeedCheck], None] | None = None,
        *, expert: bool = True,
    ) -> list[SeedCheck]:
        cached = {seed: self.cached_checks[seed] for seed in seeds
                  if seed in self.cached_checks and (not expert
                      or not self.cached_checks[seed].valid or self.cached_checks[seed].phase == "ok")}
        pending = [seed for seed in seeds if seed not in cached]
        rl = self._check_pool(pending, self.rl_executors, check_rl_seed_in_worker)
        if not expert:
            results = rl
        else:
            expert = {r.seed: r for r in self._check_pool(
                [r.seed for r in rl if r.valid], self.executors, check_seed_in_worker)}
            results = []
            for result in rl:
                if result.valid:
                    other = expert[result.seed]
                    if other.valid and not scenes_match(other.scene, result.scene):
                        other = replace(other, valid=False, phase="scene_mismatch",
                                        reason="Expert and independently initialized RL scenes differ")
                    result = replace(other, images=result.images,
                                     elapsed_seconds=other.elapsed_seconds + result.elapsed_seconds)
                results.append(result)
        results = sorted([*results, *cached.values()], key=lambda result: result.seed)
        for result in results:
            if result.valid:
                self.verified_scenes[result.seed] = result.scene
            if self.report_file is not None and result.seed not in cached:
                self.report_file.parent.mkdir(parents=True, exist_ok=True)
                with self.report_file.open("a") as handle:
                    handle.write(json.dumps({"task": self.task_name, **asdict(result)}) + "\n")
            if on_result is not None:
                on_result(result)
        return results

    def check_rl(self, seeds):
        results = self._check_pool(seeds, self.rl_executors, check_rl_seed_in_worker)
        results = [replace(result, valid=False, phase="scene_mismatch",
                           reason="RL scene changed when replayed in a different seed order")
                   if result.valid and not scenes_match(self.verified_scenes[result.seed], result.scene)
                   else result for result in results]
        if self.report_file is not None:
            with self.report_file.open("a") as handle:
                for result in results:
                    handle.write(json.dumps({"task": self.task_name, "round": "rl_replay", **asdict(result)}) + "\n")
        return results

    def _check_pool(self, seeds, executors, function):
        if not seeds:
            return []
        if not executors:
            raise RuntimeError("MultiGpuSeedChecker is not active")
        futures: dict[concurrent.futures.Future[SeedCheck], tuple[int, str]] = {}
        for index, seed in enumerate(seeds):
            executor_index = index % len(executors)
            gpu_id = self.gpu_ids[executor_index]
            future = executors[executor_index].submit(function, seed)
            futures[future] = (seed, gpu_id)

        results: list[SeedCheck] = []
        for future in concurrent.futures.as_completed(futures, timeout=900):
            seed, gpu_id = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                raise RuntimeError(
                    f"RoboTwin worker failed for seed={seed} gpu={gpu_id}"
                ) from exc
            results.append(result)
        return sorted(results, key=lambda result: result.seed)


def _canonical_seed_list(value: Any, field_name: str) -> list[int]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a JSON list")
    seeds: list[int] = []
    seen: set[int] = set()
    for raw_seed in value:
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or raw_seed < 0:
            raise ValueError(f"Invalid seed in {field_name}: {raw_seed!r}")
        if raw_seed not in seen:
            seeds.append(raw_seed)
            seen.add(raw_seed)
    return seeds


def canonicalize_task_entry(task_name: str, value: Any) -> dict[str, Any]:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ValueError(f"Seed entry for {task_name} must be a JSON object")
    entry = dict(value)
    entry["task_name"] = task_name
    for field_name in SEED_LIST_FIELDS:
        entry[field_name] = _canonical_seed_list(entry.get(field_name), field_name)
    total_tried = entry.get("total_tried", 0)
    if isinstance(total_tried, bool) or not isinstance(total_tried, int) or total_tried < 0:
        total_tried = 0
    entry["total_tried"] = total_tried
    return entry


def load_seed_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    if not path.is_file():
        raise ValueError(f"Seed JSON path is not a file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a task mapping in {path}")
    return value


def write_seed_json_atomic(path: Path, value: dict[str, Any]) -> None:
    ordered_value = {
        task_name: value[task_name]
        for task_name in SUPPORTED_TASKS
        if task_name in value
    }
    ordered_value.update({key: item for key, item in value.items() if key not in ordered_value})
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary_path = Path(temporary_name)
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(ordered_value, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def next_backup_path(path: Path) -> Path:
    first = path.with_name(f"{path.stem}_backup{path.suffix}")
    if not first.exists():
        return first
    index = 2
    while True:
        candidate = path.with_name(f"{path.stem}_backup_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
        index += 1


def initialize_overwrite(
    path: Path,
    selected_tasks: Sequence[str],
) -> tuple[dict[str, Any], Path | None]:
    if not path.exists():
        return {}, None
    original = load_seed_json(path)
    backup_path = next_backup_path(path)
    os.replace(path, backup_path)
    preserved = {
        task_name: value
        for task_name, value in original.items()
        if task_name not in selected_tasks
    }
    try:
        write_seed_json_atomic(path, preserved)
    except Exception:
        if not path.exists() and backup_path.exists():
            os.replace(backup_path, path)
        raise
    return preserved, backup_path


def known_seeds(entry: dict[str, Any]) -> set[int]:
    result: set[int] = set()
    for field_name in SEED_LIST_FIELDS:
        result.update(entry[field_name])
    return result


def candidate_seeds(config: SplitConfig, excluded: set[int]) -> Iterator[int]:
    for seed in range(config.seed_start, config.seed_end + 1):
        if seed not in excluded:
            yield seed


def append_unique(values: list[int], seed: int) -> None:
    if seed not in values:
        values.append(seed)


def rejection_field(phase: str) -> str:
    if phase in {"create_env", "setup_demo", "rl_initialize", "rl_get_obs", "rl_step", "scene_mismatch"}:
        return "setup_demo_fail_seeds"
    if phase == "play_once":
        return "play_once_fail_seeds"
    return "not_success_seeds"


def collect_task_seeds(
    task_name: str,
    data: dict[str, Any],
    output_path: Path,
    config: SplitConfig,
    checker: Any,
) -> TaskSummary:
    entry = canonicalize_task_entry(task_name, data.get(task_name))
    original_count = len(entry["success_seeds"])
    entry["success_seeds"] = [
        seed for seed in entry["success_seeds"]
        if config.seed_start <= seed <= config.seed_end
    ][:config.target_count]
    if len(entry["success_seeds"]) >= config.target_count:
        if len(entry["success_seeds"]) != original_count:
            data[task_name] = entry
            write_seed_json_atomic(output_path, data)
        print(
            f"[{task_name}] success_seeds={len(entry['success_seeds'])} target={config.target_count}; "
            "no collection needed.",
            flush=True,
        )
        return TaskSummary(
            task_name,
            original_count,
            len(entry["success_seeds"]),
            0,
            0,
            0,
            skipped=len(entry["success_seeds"]) == original_count,
        )

    excluded = known_seeds(entry)
    candidates = candidate_seeds(config, excluded)
    checked_count = 0
    new_count = 0
    rejected_count = 0

    with tqdm(
        total=config.target_count, initial=len(entry["success_seeds"]),
        desc=f"{task_name} collect", unit="seed", mininterval=2, dynamic_ncols=True,
    ) as progress:
        live_checked = 0
        live_rejected = 0

        def report(check: SeedCheck) -> None:
            nonlocal live_checked, live_rejected
            live_checked += 1
            live_rejected += int(not check.valid)
            progress.set_postfix(checked=live_checked, rejected=live_rejected, refresh=False)
            progress.update(int(check.valid and progress.n < config.target_count))

        while len(entry["success_seeds"]) < config.target_count:
            batch = []
            for _ in range(checker.capacity):
                try:
                    batch.append(next(candidates))
                except StopIteration:
                    break
            if not batch:
                break

            print(
                f"[{task_name}] checking {batch[0]}..{batch[-1]} "
                f"({len(batch)} candidates) with capacity={checker.capacity}",
                flush=True,
            )
            checks = checker.check(batch, on_result=report)
            checked_count += len(checks)
            entry["total_tried"] += len(checks)
            for check in checks:
                if check.valid:
                    if len(entry["success_seeds"]) < config.target_count:
                        append_unique(entry["success_seeds"], check.seed)
                        new_count += 1
                        print(
                            f"[{task_name}] seed={check.seed} accepted "
                            f"valid={len(entry['success_seeds'])}/{config.target_count}",
                            flush=True,
                        )
                else:
                    append_unique(entry[rejection_field(check.phase)], check.seed)
                    rejected_count += 1
                    print(
                        f"[{task_name}] seed={check.seed} rejected phase={check.phase} "
                        f"reason={check.reason}",
                        flush=True,
                    )
            data[task_name] = entry
            write_seed_json_atomic(output_path, data)

    final_count = len(entry["success_seeds"])
    if final_count < config.target_count:
        raise RuntimeError(
            f"{task_name}: collected {final_count}/{config.target_count} success seeds "
            f"before exhausting {config.seed_start}..{config.seed_end}"
        )
    return TaskSummary(
        task_name,
        original_count,
        final_count,
        checked_count,
        new_count,
        rejected_count,
    )


def audit_task_seeds(
    task_name: str,
    raw_entry: Any,
    config: SplitConfig,
    checker: Any,
    check_limit: int = 0,
    expert: bool = True,
) -> tuple[list[SeedCheck], list[str]]:
    problems: list[str] = []
    if raw_entry is None:
        return [], [f"task is missing from JSON"]
    entry = canonicalize_task_entry(task_name, raw_entry)
    raw_success = raw_entry.get("success_seeds", []) if isinstance(raw_entry, dict) else []
    if len(raw_success) != len(entry["success_seeds"]):
        problems.append("success_seeds contains duplicates")
    if len(entry["success_seeds"]) < config.target_count:
        problems.append(
            f"success seed count {len(entry['success_seeds'])} is below target "
            f"{config.target_count}"
        )

    success_seeds = entry["success_seeds"]
    if check_limit:
        success_seeds = success_seeds[:check_limit]
    failures: list[SeedCheck] = []
    with tqdm(
        total=len(success_seeds), desc=f"{task_name} audit", unit="seed",
        mininterval=2, dynamic_ncols=True,
    ) as progress:
        def report(check: SeedCheck) -> None:
            status = "passed" if check.valid else f"failed phase={check.phase}"
            tqdm.write(
                f"[{task_name}] check seed={check.seed} {status} "
                f"elapsed={check.elapsed_seconds:.2f}s reason={check.reason}",
                file=sys.stdout,
            )
            if not check.valid:
                failures.append(check)
            progress.set_postfix(passed=progress.n + 1 - len(failures), failed=len(failures), refresh=False)
            progress.update(1)

        for offset in range(0, len(success_seeds), checker.capacity):
            batch = success_seeds[offset : offset + checker.capacity]
            checker.check(batch, on_result=report, expert=expert)
    return failures, problems


def repair_task_seeds(task_name, data, output_path, config, checker):
    """Keep valid seeds in order; never publish a partially repaired task."""
    original_text = output_path.read_text() if output_path.exists() else None
    working = copy.deepcopy(data)
    entry = canonicalize_task_entry(task_name, working.get(task_name))
    original_seeds = entry["success_seeds"][:]
    # Existing entries already passed the expert when they were collected, so repair
    # reruns only the RL check on them; every replacement must pass both.
    rejected, _ = audit_task_seeds(task_name, entry, config, checker, expert=False)
    invalid = {result.seed for result in rejected}
    entry["success_seeds"] = [seed for seed in original_seeds if seed not in invalid]
    for result in rejected:
        append_unique(entry[rejection_field(result.phase)], result.seed)
    working[task_name] = entry
    with tempfile.TemporaryDirectory(prefix="robotwin_seed_repair_") as temporary:
        summary = collect_task_seeds(task_name, working, Path(temporary) / output_path.name, config, checker)
    # A second ordering checks reset/reuse in the same persistent RL processes.
    accepted = working[task_name]["success_seeds"]
    for offset in range(0, len(accepted), checker.capacity):
        batch = list(reversed(accepted))[offset:offset + checker.capacity]
        checks = checker.check_rl(batch)
        if any(not result.valid for result in checks):
            raise RuntimeError(f"Final RL replay failed; seed file was not published: {checks}")
        print(f"[{task_name}] final RL replay {min(offset + len(batch), len(accepted))}/{len(accepted)}", flush=True)
    working[task_name].pop("seed_repair", None)
    working[task_name]["seed_validation"] = {
        "protocol": "expert_rl_rgb_step_v2", "task_config": TASK_CONFIG_NAME,
        "validated_count": len(accepted), "existing_expert_provenance": "retained",
        "new_seeds_expert_replayed": True,
        "rl_passes": 2, "action_chunk_length": 25,
        "removed_seeds": sorted(invalid),
        "added_seeds": [seed for seed in accepted if seed not in set(original_seeds)],
        "report_file": str(checker.report_file) if checker.report_file else None,
    }
    if (output_path.read_text() if output_path.exists() else None) != original_text:
        raise RuntimeError(f"Seed file changed during repair: {output_path}")
    if original_text is not None:
        next_backup_path(output_path).write_text(original_text)
    write_seed_json_atomic(output_path, working)
    data.clear()
    data.update(working)
    return replace(summary, original_count=len(original_seeds),
                   checked_count=summary.checked_count + len(original_seeds),
                   rejected_count=summary.rejected_count + len(rejected))


def print_dry_run(
    args: argparse.Namespace,
    tasks: Sequence[str],
    data: dict[str, Any],
    output_path: Path,
) -> None:
    config = SPLIT_CONFIGS[args.data_split]
    mode = "check" if args.check else "repair" if args.repair else "overwrite" if args.overwrite else "fill"
    print("Dry run only; no simulator or JSON will be changed.")
    print(f"Python executable: {sys.executable}")
    print(f"Embedded RoboTwin root: {ROBOTWIN_ROOT}")
    print(f"Mode: {mode}")
    print(f"Split: {args.data_split}")
    print(f"Seed range: {config.seed_start}..{config.seed_end}")
    print(f"Target per task: {config.target_count}")
    print(f"Output JSON: {output_path}")
    print(f"Tasks: {', '.join(tasks)}")
    print(f"Requested GPUs: {'all' if args.num_gpus == 0 else args.num_gpus}")
    print(f"Workers per GPU: {args.workers_per_gpu}")
    print(
        "Curobo fused LBFGS: fixed " + CUROBO_FUSED_LBFGS
        + " (fused LBFGS and CUDA graphs disabled for the current environment)"
    )
    if args.check:
        print(f"Check limit per task: {args.check_limit or 'all'}")
    for task_name in tasks:
        raw_entry = data.get(task_name)
        count = (
            len(raw_entry.get("success_seeds", []))
            if isinstance(raw_entry, dict)
            else 0
        )
        print(f"  {task_name}: existing={count} target={config.target_count}")


def main(argv: Sequence[str] | None = None) -> int:
    global ROBOTWIN_ROOT
    args = parse_args(argv)
    if args.robotwin_root is not None:
        ROBOTWIN_ROOT = args.robotwin_root.resolve()
    tasks = normalize_tasks(args.tasks)
    validate_static_inputs(args, tasks)
    output_path = seed_json_path(args.data_split, args.seed_dir)
    config = SPLIT_CONFIGS[args.data_split]
    existing_data = load_seed_json(output_path)

    if args.dry_run:
        print_dry_run(args, tasks, existing_data, output_path)
        return 0

    if args.check:
        work_tasks = [task for task in tasks if task in existing_data]
    else:
        work_tasks = []
        for task in tasks:
            if args.overwrite or args.repair:
                work_tasks.append(task)
                continue
            entry = canonicalize_task_entry(task, existing_data.get(task))
            in_range = sum(
                config.seed_start <= seed <= config.seed_end
                for seed in entry["success_seeds"]
            )
            if in_range != config.target_count or in_range != len(entry["success_seeds"]):
                work_tasks.append(task)

    if not work_tasks:
        if args.check:
            print("No requested tasks exist in the JSON.", flush=True)
            return 1
        print("All requested tasks already meet their target; nothing to collect.")
        return 0

    available_gpus = detect_available_gpus()
    selected_gpus = select_gpus(available_gpus, args.num_gpus)
    # Validate every selected task before --overwrite moves or rewrites the JSON.
    base_args_by_task = {
        task_name: build_task_args(task_name) for task_name in work_tasks
    }
    print(
        f"Using GPUs: {', '.join(selected_gpus)}; workers per GPU: "
        f"{args.workers_per_gpu}; total concurrent environments: "
        f"{len(selected_gpus) * args.workers_per_gpu}",
        flush=True,
    )
    print(
        "Seed checks: independent RL initialization/RGB/action chunk -> expert success -> scene match; "
        "Curobo fused LBFGS=" + CUROBO_FUSED_LBFGS,
        flush=True,
    )

    if args.overwrite:
        data, backup_path = initialize_overwrite(output_path, tasks)
        if backup_path is not None:
            print(f"Backed up seed JSON: {backup_path}", flush=True)
        else:
            print(f"No existing seed JSON to back up: {output_path}", flush=True)
    else:
        data = existing_data

    failures: list[str] = []
    summaries: list[TaskSummary] = []
    if args.check:
        missing_tasks = [task for task in tasks if task not in data]
        failures.extend(f"{task}: task is missing from JSON" for task in missing_tasks)
        for task_name in work_tasks:
            base_args = base_args_by_task[task_name]
            try:
                with MultiGpuSeedChecker(
                    selected_gpus,
                    args.workers_per_gpu,
                    task_name,
                    base_args,
                    args.debug_tracebacks,
                    report_file=args.report_file,
                    resume_report=args.resume_report,
                ) as checker:
                    seed_failures, problems = audit_task_seeds(
                        task_name, data.get(task_name), config, checker,
                        args.check_limit,
                    )
                failures.extend(f"{task_name}: {problem}" for problem in problems)
                failures.extend(
                    f"{task_name}: seed={check.seed} phase={check.phase} "
                    f"reason={check.reason}"
                    for check in seed_failures
                )
            except Exception as exc:
                if args.debug_tracebacks:
                    traceback.print_exc()
                failures.append(f"{task_name}: worker failure: {type(exc).__name__}: {exc}")
    else:
        for task_name in tasks:
            if task_name not in work_tasks:
                raw_entry = data.get(task_name)
                count = (
                    len(raw_entry.get("success_seeds", []))
                    if isinstance(raw_entry, dict)
                    else 0
                )
                summaries.append(
                    TaskSummary(task_name, count, count, 0, 0, 0, skipped=True)
                )
                continue
            base_args = base_args_by_task[task_name]
            try:
                with MultiGpuSeedChecker(
                    selected_gpus,
                    args.workers_per_gpu,
                    task_name,
                    base_args,
                    args.debug_tracebacks,
                    report_file=args.report_file,
                    resume_report=args.resume_report,
                ) as checker:
                    summaries.append(
                        (repair_task_seeds if args.repair else collect_task_seeds)(
                            task_name,
                            data,
                            output_path,
                            config,
                            checker,
                        )
                    )
            except Exception as exc:
                if args.debug_tracebacks:
                    traceback.print_exc()
                failures.append(f"{task_name}: {type(exc).__name__}: {exc}")

    print("\nRoboTwin seed summary", flush=True)
    for summary in summaries:
        status = "skipped" if summary.skipped else "complete"
        print(
            f"  {summary.task_name}: {status} original={summary.original_count} "
            f"final={summary.final_count} checked={summary.checked_count} "
            f"new={summary.new_count} rejected={summary.rejected_count}",
            flush=True,
        )
    for failure in failures:
        print(f"  FAILED: {failure}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
