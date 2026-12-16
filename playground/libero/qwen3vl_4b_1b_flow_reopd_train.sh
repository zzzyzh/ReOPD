#!/bin/bash

CKPT_ROOT="${CKPT_ROOT:-ckpts}"

########################################################
# libero_spatial
########################################################
bash scripts/libero/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b libero_spatial "$CKPT_ROOT/ReOPD-LIBERO-Warmup/spatial/reopd_qwen_flow_1b_libero_spatial_warmup" "$CKPT_ROOT/ReOPD-LIBERO-Teacher/spatial/reopd_qwen_flow_4b_libero_spatial_teacher"

########################################################
# libero_object
########################################################
bash scripts/libero/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b libero_object "$CKPT_ROOT/ReOPD-LIBERO-Warmup/object/reopd_qwen_flow_1b_libero_object_warmup" "$CKPT_ROOT/ReOPD-LIBERO-Teacher/object/reopd_qwen_flow_4b_libero_object_teacher"

########################################################
# libero_goal
########################################################
bash scripts/libero/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b libero_goal "$CKPT_ROOT/ReOPD-LIBERO-Warmup/goal/reopd_qwen_flow_1b_libero_goal_warmup" "$CKPT_ROOT/ReOPD-LIBERO-Teacher/goal/reopd_qwen_flow_4b_libero_goal_teacher"

########################################################
# libero_10
########################################################
# The local export has no Flow LIBERO-Long teacher yet. Enable after adding it.
# bash scripts/libero/flow_reopd.sh qwen3vl-4b_1b qwen3vl-4b libero_10 "$CKPT_ROOT/ReOPD-LIBERO-Warmup/long/reopd_qwen_flow_1b_libero_long_warmup" "$CKPT_ROOT/ReOPD-LIBERO-Teacher/long/reopd_qwen_flow_4b_libero_long_teacher"
