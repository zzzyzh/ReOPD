"""Training state for robot checkpoints resumed with the same FSDP layout."""

import os
import random
from pathlib import Path

import numpy as np
import torch


def capture_rng_state():
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state()
    return state


def restore_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if 'cuda' in state:
        torch.cuda.set_rng_state(state['cuda'])


def atomic_torch_save(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def _to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return value


def _optimizer_layout(model, optimizers):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    return {
        key: [
            [(names[id(p)], tuple(p.shape), str(p.dtype)) for p in group['params']]
            for group in optimizer.param_groups
        ]
        for key, optimizer in optimizers.items()
    }


def save_worker_state(path, model, optimizers, schedulers, *, rank, world_size):
    """Store each rank's native optimizer shards, including FP32 master tensors."""
    atomic_torch_save({
        'version': 1,
        'rank': rank,
        'world_size': world_size,
        'layout': _optimizer_layout(model, optimizers),
        'optimizer_types': {key: type(opt).__name__ for key, opt in optimizers.items()},
        'optimizers': {key: _to_cpu(opt.state_dict()) for key, opt in optimizers.items()},
        'schedulers': {key: scheduler.state_dict() for key, scheduler in schedulers.items()},
        'rng': capture_rng_state(),
    }, Path(path) / f'training_state_rank_{rank}.pt')


def load_worker_state(path, model, optimizers, schedulers, *, rank, world_size):
    state = torch.load(Path(path) / f'training_state_rank_{rank}.pt', map_location='cpu', weights_only=False)
    if state['version'] != 1 or state['rank'] != rank or state['world_size'] != world_size:
        raise ValueError('Resume requires the checkpoint world size and rank assignment.')
    if state['layout'] != _optimizer_layout(model, optimizers):
        raise ValueError('Resume requires the checkpoint parameter order, FSDP shards and dtypes.')
    types = {key: type(opt).__name__ for key, opt in optimizers.items()}
    if state['optimizer_types'] != types or set(state['schedulers']) != set(schedulers):
        raise ValueError('Resume requires the checkpoint optimizer and scheduler types.')
    for key, optimizer in optimizers.items():
        optimizer.load_state_dict(state['optimizers'][key])
    for key, scheduler in schedulers.items():
        scheduler.load_state_dict(state['schedulers'][key])
    restore_rng_state(state['rng'])
