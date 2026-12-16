#!/usr/bin/env bash

export WANDB_BASE_URL=https://api.bandw.top

# Shared by the training launchers before applying fresh-run defaults.
# A saved training checkpoint restores its own config (including total_epochs).
run_resume_train() {
    local checkpoint="$1"
    if [[ -f "${checkpoint}/training_config.yaml" || -f "${checkpoint}/trainer_state.pt" ]]; then
        exec python -u -m verl.trainer.resume "$checkpoint"
    fi
}
