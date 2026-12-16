<div align="center">

# Leaping Beyond the Teacher via Reinforced On-Policy Distillation for Robotic Manipulation

<p align="center">
  <a href="https://zzzyzh.github.io/reopd.github.io/"><img alt="Project Page" src="https://img.shields.io/static/v1?label=Project&amp;message=Page&amp;color=blue&amp;logo=github&amp;style=for-the-badge" height="24"></a> <a href="https://arxiv.org/abs/2612.26675"><img alt="arXiv Paper" src="https://img.shields.io/static/v1?label=arXiv&amp;message=Paper&amp;color=red&amp;logo=arxiv&amp;style=for-the-badge" height="24"></a> <a href="https://huggingface.co/collections/zzzyzh/reopd"><img alt="ReOPD Weights" src="https://img.shields.io/static/v1?label=Weights&amp;message=ReOPD&amp;color=yellow&amp;logo=huggingface&amp;style=for-the-badge" height="24"></a>
</p>

</div>

## 📢 Latest News

- [2026/12/18] The [paper](https://arxiv.org/abs/2612.26675), code and checkpoints are released.

## 🔍 Overview

<!-- [![ReOPD overview](assets/teaser.png)](assets/teaser.pdf) -->

Reinforced On-Policy Distillation (ReOPD) post-trains a small vision-language-action (VLA) student with a larger SFT-trained teacher by fusing chunk-level reinforcement learning with token-level on-policy distillation (OPD). For every action token the student samples, the teacher's per-token credit and the environment's chunk-level advantage are fused into one advantage and optimized with a PPO objective. A fusion schedule lets the teacher lead early training for fast convergence and gradually hands control to the environment reward, so the student can keep improving through exploration.

This repository provides RL (PPO with GAE), OPD and ReOPD for Qwen3-VL-based VLAs with two action heads, `oft` (parallel decoding of discrete action bins) and `flow` (flow matching), on LIBERO and RoboTwin 2.0.

## 📦 1. Installation

Use Linux with NVIDIA GPUs. The setup below uses Python 3.10, CUDA 12.4 and PyTorch 2.5.0 (Hopper, sm_90); for Blackwell (sm_120), install `torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0` from the `cu128` index instead.

```bash
git clone https://github.com/zzzyzh/ReOPD.git
cd ReOPD

conda create -n reopd python=3.10 -y
conda activate reopd
python -m pip install torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt

# veRL v0.2.x supplies the remaining dependencies; the launchers put this repository's
# verl/ and transformers/ first on PYTHONPATH, so their copies are the ones used.
git clone -b v0.2.x https://github.com/volcengine/verl.git ../verl
python -m pip install -e ../verl
```

**LIBERO.**

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO
python -m pip install -e ../LIBERO
```

**RoboTwin 2.0.** Install RoboTwin into the same environment, then build the in-repo RoboTwin tree from it and the RoboTwin overlay of [SimpleVLA-RL](https://github.com/PRIME-RL/SimpleVLA-RL). See [setup/README.md](setup/README.md) for the full steps (CUDA toolchain, OIDN for Blackwell GPUs, seed collection).

```bash
bash setup/robotwin_copy.sh /path/to/RoboTwin /path/to/SimpleVLA-RL/modified_codes/robotwin2
bash setup/robotwin_precollect_seeds.sh --check-only
```

Run all commands below from the repository root with this environment activated.

## 📥 2. Weights

We build the 4B teacher from pretrained [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) and derive the 1B student by pruning the teacher’s decoder layers.

| Resource | Download | Local path |
| --- | --- | --- |
| Student SFT checkpoints (1B, `oft` and `flow`) | [zzzyzh/reopd](https://huggingface.co/collections/zzzyzh/reopd) | `ckpts/` |
| Teacher SFT checkpoints (4B, `oft` and `flow`) | [zzzyzh/reopd](https://huggingface.co/collections/zzzyzh/reopd) | `ckpts/` |

Exported SFT checkpoints contain the model, tokenizer, processor, and action normalization statistics (`stats_data.json`) in one directory. Training checkpoints (`.../model_save/actor/global_step_N/`) also contain the training state and use `statistics.json`; they can be resumed or evaluated.

```text
ReOPD/
├── ckpts/
│   └── <student_sft|teacher_sft>/
│       ├── config.json, model*.safetensors, tokenizer and processor files
│       └── stats_data.json
└── outputs/exps/                 # Created by training
    └── ReOPD-<LIBERO|RoboTwin>/<dataset>_<rl|opd|reopd>/<experiment>/
        ├── model_save/actor/global_step_N/
        ├── outputs/              # Hydra run directory
        └── wandb/
```

## 🚀 3. Training

Each recipe has its own launcher, `scripts/<benchmark>/<head>_<method>.sh`, which takes the positional arguments below. LIBERO launchers also accept trailing Hydra overrides and the environment variables `WANDB_MODE`, `RL_BASE_DIR`, `NUM_GPUS`, `VAL_ONLY`, `VAL_BEFORE_TRAIN`, and `SAVE_ROLLOUT_VIDEO`.

| Launcher | Method | Arguments |
| --- | --- | --- |
| `{oft,flow}_rl.sh` | RL: PPO with GAE for the 4B and 1B baselines | `MODEL TASK SFT_CKPT` |
| `oft_opd.sh` | OPD: on-policy distillation from the teacher | `STUDENT TEACHER TASK STUDENT_CKPT TEACHER_CKPT` |
| `flow_opd.sh` | OPD | `STUDENT TEACHER TASK STUDENT_CKPT TEACHER_CKPT` |
| `oft_reopd.sh` | ReOPD: RL and OPD fused at the advantage level | `STUDENT TEACHER TASK STUDENT_CKPT TEACHER_CKPT` |
| `flow_reopd.sh` | ReOPD | `STUDENT TEACHER TASK STUDENT_CKPT TEACHER_CKPT` |

`TASK` is one of `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` for `scripts/libero/` and `robotwin2_<task>` for `scripts/robotwin/` (e.g. `robotwin2_lift_pot`). The header of each launcher documents its arguments and choices. The examples below use one node with 8 GPUs (`NUM_GPUS` and `NUM_NODES` in the scripts).

**RL baseline.** Train the 4B model with RL from its SFT checkpoint:

```bash
bash scripts/libero/oft_rl.sh qwen3vl-4b libero_spatial ckpts/<teacher_sft>
```

**ReOPD.** Initialize the 1B student and the 4B teacher from their SFT checkpoints:

```bash
bash scripts/libero/oft_reopd.sh qwen3vl-4b_1b qwen3vl-4b libero_spatial \
    ckpts/<student_sft> \
    ckpts/<teacher_sft>
```

**OPD baseline.**

```bash
bash scripts/libero/oft_opd.sh qwen3vl-4b_1b qwen3vl-4b libero_spatial \
    ckpts/<student_sft> ckpts/<teacher_sft>
```

## 🎬 4. Evaluation

Training validates the policy before the first update and every 5 updates, and logs the success rates as `val/test_score/*` to the console and W&B. To evaluate a checkpoint without training, set `VAL_ONLY=True` and pass the checkpoint as `SFT_CKPT` (for RoboTwin, set `VAL_ONLY` inside its launcher):

```bash
VAL_ONLY=True WANDB_MODE=offline bash scripts/libero/oft_rl.sh qwen3vl-4b_1b libero_spatial \
    outputs/exps/ReOPD-LIBERO/libero_spatial_reopd/<experiment>/model_save/actor/global_step_N
```

The checkpoint can also be an SFT `tfmr/` directory. With `VAL_ONLY=True` a training checkpoint is not resumed; the run validates once and exits, and its experiment name ends in `_eval_<checkpoint name>_1107`.

## 📜 Citation

```bibtex
@article{yan2026reopd,
  title={Leaping Beyond the Teacher via Reinforced On-Policy Distillation for Robotic Manipulation},
  author={Yan, Zhonghao and Chen, Hao and Han, Nuowei and Wu, Di and Zhang, Xuheng and Zhang, Odin and Jia, Peng and Heng, Pheng-Ann},
  journal={arXiv preprint arXiv:2612.26675},
  year={2026}
}
```

## 🙏 Acknowledgements

This codebase builds on [veRL](https://github.com/volcengine/verl), [SimpleVLA-RL](https://github.com/PRIME-RL/SimpleVLA-RL) and [LaST-R1](https://siriyep.github.io/last-r1/), and uses [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin).

## License

This project is released under the [MIT License](LICENSE).
