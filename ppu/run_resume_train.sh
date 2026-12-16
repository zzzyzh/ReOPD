#!/usr/bin/env bash

export WANDB_BASE_URL=https://api.bandw.top

# Restore the saved training config/state using the PPU runtime.
run_resume_train() {
    local checkpoint="$1"
    if [[ -f "${checkpoint}/training_config.yaml" || -f "${checkpoint}/trainer_state.pt" ]]; then
        checkpoint="$(realpath -m "$checkpoint")" || exit 1
        if [[ "${ROBOT_PLATFORM:-}" == "ALOHA" ]]; then
            # Match the fresh-run SwiftShader setup before changing directory.
            local render_workdir
            render_workdir="$(mktemp -d "${PPU_RUNTIME_ROOT}/render.XXXXXX")" || exit 1
            printf '[Processor]\nThreadCount=8\n' > "$render_workdir/SwiftShader.ini" || exit 1
            export ROBOTWIN_ENV_THREAD_WORKERS=16
            cd "$render_workdir" || exit 1
        fi
        exec "$PPU_PYTHON" -u -m verl.trainer.resume "$checkpoint" \
            "trainer.runtime_env=${REPO_ROOT}/ppu/runtime_env.json"
    fi
}
