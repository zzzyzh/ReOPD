#!/bin/bash

CKPT_ROOT=ckpts
# /path/to/ckpt marks a 4B checkpoint that is not released; set your own.

########################################################
# robotwin2_lift_pot
########################################################
bash scripts/robotwin/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b robotwin2_lift_pot "$CKPT_ROOT/ReOPD-RoboTwin-Warmup/lift_pot/reopd_qwen_flow_1b_robotwin_lift_pot_warmup" /path/to/ckpt

########################################################
# robotwin2_beat_block_hammer
########################################################
bash scripts/robotwin/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b robotwin2_beat_block_hammer "$CKPT_ROOT/ReOPD-RoboTwin-Warmup/beat_block_hammer/reopd_qwen_flow_1b_robotwin_beat_block_hammer_warmup" /path/to/ckpt

########################################################
# robotwin2_pick_dual_bottles
########################################################
bash scripts/robotwin/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b robotwin2_pick_dual_bottles "$CKPT_ROOT/ReOPD-RoboTwin-Warmup/pick_dual_bottles/reopd_qwen_flow_1b_robotwin_pick_dual_bottles_warmup" "$CKPT_ROOT/ReOPD-RoboTwin-Teacher/pick_dual_bottles/reopd_qwen_flow_4b_robotwin_pick_dual_bottles_teacher"

########################################################
# robotwin2_place_phone_stand
########################################################
bash scripts/robotwin/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b robotwin2_place_phone_stand "$CKPT_ROOT/ReOPD-RoboTwin-Warmup/place_phone_stand/reopd_qwen_flow_1b_robotwin_place_phone_stand_warmup" "$CKPT_ROOT/ReOPD-RoboTwin-Teacher/place_phone_stand/reopd_qwen_flow_4b_robotwin_place_phone_stand_teacher"

########################################################
# robotwin2_move_can_pot
########################################################
bash scripts/robotwin/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b robotwin2_move_can_pot "$CKPT_ROOT/ReOPD-RoboTwin-Warmup/move_can_pot/reopd_qwen_flow_1b_robotwin_move_can_pot_warmup" /path/to/ckpt

########################################################
# robotwin2_place_a2b_left
########################################################
bash scripts/robotwin/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b robotwin2_place_a2b_left "$CKPT_ROOT/ReOPD-RoboTwin-Warmup/place_a2b_left/reopd_qwen_flow_1b_robotwin_place_a2b_left_warmup" "$CKPT_ROOT/ReOPD-RoboTwin-Teacher/place_a2b_left/reopd_qwen_flow_4b_robotwin_place_a2b_left_teacher"

########################################################
# robotwin2_place_empty_cup
########################################################
bash scripts/robotwin/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b robotwin2_place_empty_cup "$CKPT_ROOT/ReOPD-RoboTwin-Warmup/place_empty_cup/reopd_qwen_flow_1b_robotwin_place_empty_cup_warmup" "$CKPT_ROOT/ReOPD-RoboTwin-Teacher/place_empty_cup/reopd_qwen_flow_4b_robotwin_place_empty_cup_teacher"

########################################################
# robotwin2_handover_mic
########################################################
bash scripts/robotwin/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b robotwin2_handover_mic "$CKPT_ROOT/ReOPD-RoboTwin-Warmup/handover_mic/reopd_qwen_flow_1b_robotwin_handover_mic_warmup" "$CKPT_ROOT/ReOPD-RoboTwin-Teacher/handover_mic/reopd_qwen_flow_4b_robotwin_handover_mic_teacher"

########################################################
# robotwin2_handover_block
########################################################
bash scripts/robotwin/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b robotwin2_handover_block "$CKPT_ROOT/ReOPD-RoboTwin-Warmup/handover_block/reopd_qwen_flow_1b_robotwin_handover_block_warmup" /path/to/ckpt

########################################################
# robotwin2_stack_bowls_two
########################################################
bash scripts/robotwin/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b robotwin2_stack_bowls_two "$CKPT_ROOT/ReOPD-RoboTwin-Warmup/stack_bowls_two/reopd_qwen_flow_1b_robotwin_stack_bowls_two_warmup" "$CKPT_ROOT/ReOPD-RoboTwin-Teacher/stack_bowls_two/reopd_qwen_flow_4b_robotwin_stack_bowls_two_teacher"

########################################################
# robotwin2_blocks_ranking_rgb
########################################################
bash scripts/robotwin/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b robotwin2_blocks_ranking_rgb "$CKPT_ROOT/ReOPD-RoboTwin-Warmup/blocks_ranking_rgb/reopd_qwen_flow_1b_robotwin_blocks_ranking_rgb_warmup" "$CKPT_ROOT/ReOPD-RoboTwin-Teacher/blocks_ranking_rgb/reopd_qwen_flow_4b_robotwin_blocks_ranking_rgb_teacher"

########################################################
# robotwin2_put_bottles_dustbin
########################################################
bash scripts/robotwin/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b robotwin2_put_bottles_dustbin "$CKPT_ROOT/ReOPD-RoboTwin-Warmup/put_bottles_dustbin/reopd_qwen_flow_1b_robotwin_put_bottles_dustbin_warmup" "$CKPT_ROOT/ReOPD-RoboTwin-Teacher/put_bottles_dustbin/reopd_qwen_flow_4b_robotwin_put_bottles_dustbin_teacher"
