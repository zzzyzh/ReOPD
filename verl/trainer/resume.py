"""Resume a robot run using the original training environment.

    python -m verl.trainer.resume /path/model_save/actor/global_step_100
    python -m verl.trainer.resume /path/model_save/actor/global_step_100 trainer.total_epochs=600

total_epochs is the total target, including completed epochs. Optimizer warmup
and ReOPD fusion keep their saved schedule horizons. Every resume creates a new
W&B run and checkpoint directory. Initial validation is logged at the restored
global step; the next training update is logged at that step + 1.
Native optimizer shards require the same FSDP world size and parameter layout.
Model-only checkpoints saved before training-state support remain warm starts.

The launchers in scripts/{libero,robotwin}/ also accept a training checkpoint
as their SFT/student checkpoint argument and resume it through this module
(not when the launcher sets VAL_ONLY=True). The saved
training_config.yaml supplies the original epoch target and experiment name;
fresh-run shell defaults are not applied.
Overrides update existing parameter fields in the saved experiment name.
A custom trainer.experiment_name takes precedence over automatic field updates.
Resumed names append from_<step> (or insert it before a trailing date stamp,
e.g. experiment_epochs500_from_95_1026). Explicit Hydra overrides remain supported.
"""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import sys

import torch
from omegaconf import OmegaConf


def update_resume_experiment_name(saved_config, config, fusion_steps=None):
    """Update existing name fields whose effective config values changed.

    Preserve unmodified spelling, dates and earlier resume markers. Custom
    names and options not represented in the original name are left alone.
    ReOPD also records its restored fusion horizon separately from total epochs.
    """
    name = str(config.trainer.experiment_name)
    if name != str(saved_config.trainer.experiment_name):
        return name

    number = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
    actor = 'actor_rollout_ref.actor.'
    optim = actor + 'optim.'
    model = 'actor_rollout_ref.model.'
    rollout_temp = 'actor_rollout_ref.rollout.temperature'
    mode = 'reopd' if OmegaConf.select(config, 'reopd') is not None else (
        'opd' if OmegaConf.select(config, 'opd') is not None else 'rl'
    )

    def select(cfg, path):
        return OmegaConf.select(cfg, path)

    def decimal(value):
        return str(float(value))

    def compact(value):
        return re.sub(r'e([+-])0+(\d+)', r'e\1\2', str(value))

    def update(pattern, fields):
        # Each named capture corresponds to one config value, even in paired
        # temperatures/LRs. Replace right to left to preserve capture offsets.
        nonlocal name

        def replace(match):
            text = match.group()
            edits = []
            for group, (path, formatter) in fields.items():
                new = select(config, path)
                if match.group(group) is not None and new is not None and new != select(saved_config, path):
                    edits.append((match.start(group) - match.start(),
                                  match.end(group) - match.start(), formatter(new)))
            for start, end, value in sorted(edits, reverse=True):
                text = text[:start] + value + text[end:]
            return text

        name = re.sub(pattern, replace, name)

    update(rf'_epochs(?P<v>{number})(?=_|$)', {'v': ('trainer.total_epochs', str)})
    if mode == 'reopd':
        # The resumed fusion clock comes from training state, not a new epoch
        # target. Older run names only recorded epochs when both clocks matched.
        if fusion_steps is None:
            fusion_steps = select(saved_config, 'reopd.strategy.total_steps')
        if fusion_steps is None:
            fusion_steps = saved_config.trainer.total_epochs
        name = re.sub(rf'(_epochs{number})(?:_fusion{number})?(?=_|$)',
                      lambda match: f'{match[1]}_fusion{fusion_steps}', name, count=1)
    update(rf'_warmup(?P<v>{number})(?=_|$)', {'v': (optim + 'lr_warmup_steps_ratio', decimal)})
    update(rf'_lr(?P<v>{number})(?=_|$)', {'v': (optim + 'lr', compact)})
    update(rf'_lr{number}_(?P<v>{number})(?=_clip)', {'v': (optim + 'value_head_lr', compact)})
    update(rf'_clip(?P<high>{number})_(?P<low>{number})(?=_|$)', {
        'high': (actor + 'clip_ratio_high', decimal), 'low': (actor + 'clip_ratio_low', decimal),
    })
    update(r'_adam_(?P<beta>\d+_\d+)_(?P<dtype>bf16|fp32)(?=_|$)', {
        'beta': (optim + 'betas.1', lambda v: decimal(v).replace('.', '_')),
        'dtype': (optim + 'adam_dtype', str),
    })
    update(r'_s(?P<v>\d+)(?=_(?:sde\d+_)?eta)', {'v': (model + 'flow_num_steps', str)})
    update(r'_sde(?P<v>\d+)(?=_eta)', {'v': (model + 'flow_sde_steps', str)})
    update(rf'_eta(?P<v>{number})(?=_|$)', {'v': (model + 'flow_noise_level', decimal)})

    if mode == 'rl':
        update(rf'_temp(?P<v>{number})(?=_|$)', {'v': (rollout_temp, decimal)})
    else:
        # ReOPD has a separate rollout temperature and a teacher/student pair.
        if mode == 'reopd':
            update(rf'_rl_temp(?P<v>{number})(?=_opd)', {'v': (rollout_temp, decimal)})
        update(rf'(?<!_rl)_temp(?P<teacher>{number})_(?P<student>{number})(?=_|$)', {
            'teacher': (mode + '.teacher_temperature', decimal),
            'student': (mode + '.opd_temperature' if mode == 'reopd' else rollout_temp, decimal),
        })

    if mode == 'opd':
        # These are existing optional fields in the OFT naming templates.
        support = r'(?:only_stu|only_tch|intersection|union)'
        weight = r'(?:student_p|teacher_p|none)'
        paths = ['opd.' + key for key in ('top_k', 'top_k_strategy', 'reward_weight_mode')]
        if any(select(config, path) != select(saved_config, path) for path in paths):
            top_k, strategy, reward_weight = [select(config, path) for path in paths]
            if top_k is not None:
                tag = 'sample' if top_k == 0 else f'topk{top_k}_{strategy}_{reward_weight}'
                name = re.sub(rf'_(?:sample|topk\d+(?:_{support}_{weight})?)(?=_(?:epochs|temp))',
                              lambda _: '_' + tag, name)

    return name


def resume_experiment_name(experiment_name, step, attempt=1):
    """Keep the source name/date and insert the resume step before the date."""
    prefix, separator, stamp = experiment_name.rpartition('_')
    marker = f'from_{step}' if attempt == 1 else f'from_{step}_{attempt}'
    if separator and re.fullmatch(r'(?:\d{4}|\d{8})(?:T\d{6}\d*Z)?', stamp):
        return f'{prefix}_{marker}_{stamp}'
    return f'{experiment_name}_{marker}'


def build_resume_command(checkpoint, overrides):
    checkpoint = Path(checkpoint).resolve()
    if not (checkpoint / 'trainer_state.pt').is_file() or not (checkpoint / 'training_config.yaml').is_file():
        raise ValueError('Resume requires trainer_state.pt and training_config.yaml; old model-only checkpoints cannot resume.')
    state = torch.load(checkpoint / 'trainer_state.pt', map_location='cpu', weights_only=False)
    entrypoint = {
        'RLTrainer': 'verl.trainer.main_ppo',
        'OPDTrainer': 'verl.trainer.main_opd',
        'ReOPDTrainer': 'verl.trainer.main_reopd',
    }[state['trainer_type']]
    model_dir = checkpoint.parent.parent
    run_dir = model_dir.parent
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    command = [
        sys.executable, '-m', entrypoint,
        '--config-path', str(checkpoint), '--config-name', 'training_config',
        f'trainer.resume_from={checkpoint}',
        f'trainer.default_local_dir={model_dir}',
        f'actor_rollout_ref.model.path={checkpoint}',
        f'actor_rollout_ref.rollout.pretrained_checkpoint={checkpoint}',
        f'actor_rollout_ref.rollout.data_status={checkpoint / "statistics.json"}',
        f'hydra.run.dir={run_dir / "outputs" / ("resume_" + stamp)}',
        *overrides,
    ]
    return command, run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', help='.../model_save/actor/global_step_N')
    parser.add_argument('overrides', nargs='*', help='Hydra overrides, e.g. trainer.total_epochs=600')
    args = parser.parse_args()
    command, run_dir = build_resume_command(args.checkpoint, args.overrides)
    os.environ.setdefault('WANDB_DIR', str(run_dir / 'wandb'))
    os.environ.setdefault('ROLLOUT_DIR', str(run_dir / 'rollouts'))
    os.execv(sys.executable, command)


if __name__ == '__main__':
    main()
