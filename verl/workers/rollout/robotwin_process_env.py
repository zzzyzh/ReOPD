"""Persistent SAPIEN environment processes owned by one rollout worker."""

import ctypes
import gc
import multiprocessing
import os
import signal
import sys
import threading
import traceback

import numpy as np


def can_use_process_envs(seeds, max_workers, randomization):
    """Keep animated-light episodes on their shared-parent-RNG execution path."""
    if len(seeds) > max_workers:
        return False
    if not randomization.get("random_light", False):
        return True
    rate = randomization.get("crazy_random_light_rate", 0)
    return not any(np.random.RandomState(int(seed)).rand() < rate for seed in seeds)


def select_process_envs(seeds, max_workers, randomization):
    if len(seeds) > max_workers:
        return set()
    return {
        index for index, seed in enumerate(seeds)
        if can_use_process_envs([seed], max_workers, randomization)
    }


def _serve_environment(connection, factory, parent_pid):
    # Ray workers may be terminated before Python destructors run.
    if sys.platform == "linux":
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)
        if os.getppid() != parent_pid:
            return
    import torch

    wrappers = {}
    try:
        while True:
            command, payload = connection.recv()
            try:
                if command == "shutdown":
                    break
                slot, payload = payload
                if command == "initialize":
                    if slot in wrappers:
                        wrappers.pop(slot).close()
                        gc.collect()
                        torch.cuda.empty_cache()
                    wrapper = factory(*payload)
                    wrappers[slot] = wrapper
                    try:
                        wrapper.initialize()
                        result = {
                            "instruction": wrapper.get_instruction(),
                            "numpy_rng_state": wrapper.numpy_rng_state,
                            "torch_rng_state": wrapper.torch_rng_state,
                            "observation": wrapper.get_obs(),
                        }
                    except Exception:
                        # A failed initialize never marks the parent proxy ready,
                        # so proxy.close() cannot clean up this partial scene.
                        wrappers.pop(slot)
                        try:
                            wrapper.close()
                        finally:
                            wrapper = None
                            gc.collect()
                            torch.cuda.empty_cache()
                        raise
                elif command == "step":
                    wrapper = wrappers[slot]
                    if payload["numpy_rng_state"] is not None:
                        np.random.set_state(payload["numpy_rng_state"])
                    observation, done = wrapper.step(payload["action"])
                    result = {
                        "observation": observation,
                        "done": done,
                        "active": wrapper.active,
                        "complete": wrapper.complete,
                        "finish_step": wrapper.finish_step,
                        "numpy_rng_state": np.random.get_state(),
                    }
                elif command == "step_uses_numpy_rng":
                    result = wrappers[slot].step_uses_numpy_rng(payload)
                elif command == "get_obs":
                    result = wrappers[slot].get_obs()
                elif command == "close_env":
                    if slot in wrappers:
                        wrappers.pop(slot).close()
                    wrapper = None
                    # Simulator objects contain reference cycles; their CUDA
                    # allocations must not occupy memory during PPO updates.
                    result = observation = None
                    gc.collect()
                    torch.cuda.empty_cache()
                else:
                    raise ValueError(f"Unknown RoboTwin environment command: {command}")
                connection.send((True, result))
            except Exception:
                connection.send((False, traceback.format_exc()))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        for wrapper in wrappers.values():
            wrapper.close()
        connection.close()


class _EnvironmentProcess:
    def __init__(self, context, factory):
        self.connection, child = context.Pipe()
        self.process = context.Process(
            target=_serve_environment,
            args=(child, factory, os.getpid()),
            daemon=True,
        )
        self.process.start()
        child.close()
        self.lock = threading.Lock()

    def call(self, command, slot, payload=None, timeout=120):
        with self.lock:
            if not self.process.is_alive():
                raise RuntimeError(f"RoboTwin environment process {self.process.pid} exited")
            self.connection.send((command, (slot, payload)))
            if not self.connection.poll(timeout):
                self.process.terminate()
                self.process.join(timeout=5)
                raise TimeoutError(f"RoboTwin environment command {command} exceeded {timeout}s")
            ok, result = self.connection.recv()
            if not ok:
                raise RuntimeError(f"RoboTwin environment process failed:\n{result}")
            return result

    def request_shutdown(self):
        if self.process.is_alive():
            try:
                self.connection.send(("shutdown", None))
            except (BrokenPipeError, EOFError):
                pass

    def join(self):
        self.process.join(timeout=5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=5)
        self.connection.close()


class RobotwinProcessEnv:
    def __init__(self, worker, slot, rng_lock, task_name, trial_id, trial_seed, config, version):
        self.worker = worker
        self.slot = slot
        self.rng_lock = rng_lock
        self.task_name = task_name
        self.trial_id = trial_id
        self.trial_seed = trial_seed
        self.config = config
        self.version = version
        self.active = True
        self.complete = False
        self.finish_step = 0
        self._initialized = False
        self._initial_observation = None

    def initialize(self):
        result = self.worker.call(
            "initialize",
            self.slot,
            (self.task_name, self.trial_id, self.trial_seed, self.config, self.version),
            timeout=360,
        )
        self._initialized = True
        self.instruction = result["instruction"]
        self.numpy_rng_state = result["numpy_rng_state"]
        self.torch_rng_state = result["torch_rng_state"]
        self._initial_observation = result["observation"]

    def get_instruction(self):
        return self.instruction

    def get_obs(self):
        if self._initial_observation is not None:
            observation, self._initial_observation = self._initial_observation, None
            return observation
        return self.worker.call("get_obs", self.slot)

    def step(self, action):
        timeout = float(os.environ.get("ROBOTWIN_STEP_TIMEOUT_SECONDS", "120"))
        uses_rng = self.worker.call("step_uses_numpy_rng", self.slot, action, timeout=timeout)
        if uses_rng:
            # A stopped arm gets random TOPP jitter. Consume the same shared
            # stream as the original in-process simulator, not a child stream.
            with self.rng_lock:
                result = self.worker.call(
                    "step", self.slot,
                    {"action": action, "numpy_rng_state": np.random.get_state()},
                    timeout=timeout,
                )
                np.random.set_state(result["numpy_rng_state"])
        else:
            result = self.worker.call(
                "step", self.slot, {"action": action, "numpy_rng_state": None},
                timeout=timeout,
            )
        for key in ("active", "complete", "finish_step"):
            setattr(self, key, result[key])
        return result["observation"], result["done"]

    def close(self):
        self._initial_observation = None
        if self._initialized and self.worker.process.is_alive():
            self.worker.call("close_env", self.slot)
        self._initialized = False


class RobotwinEnvProcessPool:
    def __init__(self, max_workers, factory):
        self.max_workers = max_workers
        # Preserve the model's environment batch while sharing CUDA contexts;
        # sixteen independent contexts leave too little memory for PPO updates.
        self.max_processes = min(max_workers, 8)
        self.factory = factory
        self.context = multiprocessing.get_context("spawn")
        self.workers = []
        self.rng_lock = threading.Lock()

    def make_env(self, index, *args, **kwargs):
        if index >= self.max_workers:
            raise ValueError("RoboTwin process pool capacity exceeded")
        process_index = index % self.max_processes
        while len(self.workers) <= process_index:
            self.workers.append(_EnvironmentProcess(self.context, self.factory))
        return RobotwinProcessEnv(self.workers[process_index], index, self.rng_lock, *args, **kwargs)

    def close(self):
        for worker in self.workers:
            worker.request_shutdown()
        for worker in self.workers:
            worker.join()
        self.workers.clear()
