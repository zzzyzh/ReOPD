"""Validate seed files using the same mixed process/thread batching as RL."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / "verl/utils/envs/robotwin2"


def validate_worker(gpu, records, output, batch_size, step_chunks):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["USE_TF"] = os.environ["USE_FLAX"] = "0"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("VK_ICD_FILENAMES", str(ROOT / "setup/nvidia_vulkan_icd.json"))
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(ROOT / "setup/nvidia_egl_vendor.json"))
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(RUNTIME), str(RUNTIME / "description/utils"), str(ROOT)]
    import gc
    import numpy as np
    import torch
    import yaml
    from omegaconf import OmegaConf
    from robotwin_seed_validation import validate_rgb
    from verl.workers.rollout.rob_rollout import RobotwinEnvWrapper
    from verl.workers.rollout.robotwin_process_env import RobotwinEnvProcessPool, select_process_envs

    torch.cuda.set_device(0)
    config = OmegaConf.create({"twin2_task_config": "demo_randomized",
                               "action_chunks_len": 25, "action_token_len": 14})
    randomization = yaml.safe_load((RUNTIME / "task_config/demo_randomized.yml").read_text())["domain_randomization"]
    pool = RobotwinEnvProcessPool(batch_size, RobotwinEnvWrapper)
    try:
        with ThreadPoolExecutor(max_workers=batch_size) as threads:
            for offset in range(0, len(records), batch_size):
                batch = records[offset:offset + batch_size]
                process_indices = select_process_envs([r["seed"] for r in batch], batch_size, randomization)
                wrappers = []
                rows = [{**record, "gpu": gpu, "status": "pending",
                         "backend": "process" if index in process_indices else "thread"}
                        for index, record in enumerate(batch)]
                started = time.monotonic()
                phase = "initialize"
                try:
                    for index, record in enumerate(batch):
                        arguments = (record["task"], record["seed"], record["seed"], config)
                        wrapper = (pool.make_env(index, *arguments, version="2.0")
                                   if index in process_indices else RobotwinEnvWrapper(*arguments, version="2.0"))
                        if index not in process_indices:
                            wrapper.numpy_rng_lock = pool.rng_lock
                        wrappers.append(wrapper)
                    futures = {threads.submit(wrapper.initialize): index for index, wrapper in enumerate(wrappers)}
                    for future in as_completed(futures, timeout=360):
                        future.result()
                    if process_indices:
                        last = wrappers[-1]
                        np.random.set_state(last.numpy_rng_state)
                        torch.manual_seed(last.trial_seed)
                        torch.set_rng_state(torch.from_numpy(np.frombuffer(last.torch_rng_state, dtype=np.uint8).copy()))
                    phase = "initial_rgb"
                    observations = [wrapper.get_obs() for wrapper in wrappers]
                    for row, obs in zip(rows, observations):
                        row["images"] = [validate_rgb(obs)]
                    for step in range(step_chunks):
                        phase = f"step_{step + 1}"
                        futures = {}
                        for index, (wrapper, obs) in enumerate(zip(wrappers, observations)):
                            action = np.repeat(np.asarray(obs["joint_action"]["vector"])[None], 25, axis=0)
                            futures[threads.submit(wrapper.step, action)] = index
                        for future in as_completed(futures, timeout=180):
                            index = futures[future]
                            observations[index], _ = future.result()
                            rows[index]["images"].append(validate_rgb(observations[index]))
                    for row in rows:
                        row.update(status="passed", action_chunks=step_chunks)
                except Exception:
                    for row in rows:
                        row.update(status="failed", phase=phase, traceback=traceback.format_exc())
                    raise
                finally:
                    with Path(output).open("a") as handle:
                        for row in rows:
                            handle.write(json.dumps(row) + "\n")
                    for wrapper in wrappers:
                        wrapper.close()
                    wrappers.clear()
                    gc.collect()
                    torch.cuda.empty_cache()
                print(f"GPU {gpu}: {offset + len(batch)}/{len(records)} seeds passed ({time.monotonic() - started:.1f}s)", flush=True)
    finally:
        pool.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task", default="put_bottles_dustbin")
    parser.add_argument("--gpus", nargs="+", default=[str(i) for i in range(8)])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--step-chunks", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1 or args.step_chunks < 1:
        parser.error("batch-size and step-chunks must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for split in ("train", "eval"):
        data = json.loads((args.seed_dir / f"robotwin2_{split}_seeds.json").read_text())
        records.extend({"task": args.task, "split": split, "index": index, "seed": seed}
                       for index, seed in enumerate(data[args.task]["success_seeds"]))
    context = multiprocessing.get_context("spawn")
    processes = []
    outputs = []
    for index, gpu in enumerate(args.gpus):
        output = args.output_dir / f"gpu_{gpu}.jsonl"
        if output.exists():
            raise FileExistsError(f"Use a new validation output directory: {output}")
        outputs.append(output)
        process = context.Process(target=validate_worker,
                                  args=(gpu, records[index::len(args.gpus)], output, args.batch_size, args.step_chunks))
        process.start()
        processes.append(process)
    try:
        for process in processes:
            process.join()
        if any(process.exitcode != 0 for process in processes):
            raise RuntimeError("RL batch validation failed; see per-GPU records")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()
    rows = [json.loads(line) for path in outputs for line in path.read_text().splitlines()]
    expected = {(r["split"], r["index"], r["seed"]) for r in records}
    actual = {(r["split"], r["index"], r["seed"]) for r in rows if r["status"] == "passed"}
    if expected != actual or len(rows) != len(records):
        raise RuntimeError("Incomplete RL validation coverage")
    summary = {"task": args.task, "passed": len(rows), "failed": 0, "batch_size": args.batch_size,
               "step_chunks": args.step_chunks, "gpus": args.gpus,
               "process_seeds": sum(r["backend"] == "process" for r in rows),
               "thread_seeds": sum(r["backend"] == "thread" for r in rows)}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
