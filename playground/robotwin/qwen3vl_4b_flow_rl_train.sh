#!/bin/bash

CKPT_ROOT=ckpts
# /path/to/ckpt marks a 4B checkpoint that is not released; set your own.

########################################################
# robotwin2_lift_pot
########################################################
bash scripts/robotwin/flow_rl.sh qwen3vl-4b robotwin2_lift_pot /path/to/ckpt

########################################################
# robotwin2_beat_block_hammer
########################################################
bash scripts/robotwin/flow_rl.sh qwen3vl-4b robotwin2_beat_block_hammer /path/to/ckpt

########################################################
# robotwin2_pick_dual_bottles
########################################################
bash scripts/robotwin/flow_rl.sh qwen3vl-4b robotwin2_pick_dual_bottles /path/to/ckpt

########################################################
# robotwin2_place_phone_stand
########################################################
bash scripts/robotwin/flow_rl.sh qwen3vl-4b robotwin2_place_phone_stand /path/to/ckpt

########################################################
# robotwin2_move_can_pot
########################################################
bash scripts/robotwin/flow_rl.sh qwen3vl-4b robotwin2_move_can_pot /path/to/ckpt

########################################################
# robotwin2_place_a2b_left
########################################################
bash scripts/robotwin/flow_rl.sh qwen3vl-4b robotwin2_place_a2b_left /path/to/ckpt

########################################################
# robotwin2_place_empty_cup
########################################################
bash scripts/robotwin/flow_rl.sh qwen3vl-4b robotwin2_place_empty_cup /path/to/ckpt

########################################################
# robotwin2_handover_mic
########################################################
bash scripts/robotwin/flow_rl.sh qwen3vl-4b robotwin2_handover_mic /path/to/ckpt

########################################################
# robotwin2_handover_block
########################################################
bash scripts/robotwin/flow_rl.sh qwen3vl-4b robotwin2_handover_block /path/to/ckpt

########################################################
# robotwin2_stack_bowls_two
########################################################
bash scripts/robotwin/flow_rl.sh qwen3vl-4b robotwin2_stack_bowls_two /path/to/ckpt

########################################################
# robotwin2_blocks_ranking_rgb
########################################################
bash scripts/robotwin/flow_rl.sh qwen3vl-4b robotwin2_blocks_ranking_rgb /path/to/ckpt

########################################################
# robotwin2_put_bottles_dustbin
########################################################
bash scripts/robotwin/flow_rl.sh qwen3vl-4b robotwin2_put_bottles_dustbin /path/to/ckpt
