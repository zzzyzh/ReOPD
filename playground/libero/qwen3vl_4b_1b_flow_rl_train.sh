#!/bin/bash

CKPT_ROOT="${CKPT_ROOT:-ckpts}"

########################################################
# libero_spatial
########################################################
bash scripts/libero/flow_rl.sh qwen3vl-4b_1b libero_spatial "$CKPT_ROOT/ReOPD-LIBERO-Warmup/spatial/reopd_qwen_flow_1b_libero_spatial_warmup"

########################################################
# libero_object
########################################################
bash scripts/libero/flow_rl.sh qwen3vl-4b_1b libero_object "$CKPT_ROOT/ReOPD-LIBERO-Warmup/object/reopd_qwen_flow_1b_libero_object_warmup"

########################################################
# libero_goal
########################################################
bash scripts/libero/flow_rl.sh qwen3vl-4b_1b libero_goal "$CKPT_ROOT/ReOPD-LIBERO-Warmup/goal/reopd_qwen_flow_1b_libero_goal_warmup"

########################################################
# libero_10
########################################################
bash scripts/libero/flow_rl.sh qwen3vl-4b_1b libero_10 "$CKPT_ROOT/ReOPD-LIBERO-Warmup/long/reopd_qwen_flow_1b_libero_long_warmup"
