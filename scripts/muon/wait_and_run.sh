#!/usr/bin/env bash
# Run the grid; every run waits on its own for ANY torch-visible GPU with RESERVE_GB free (polls every GPU_POLL_S s)
# and grabs the memory the moment it frees up. Restarts run_grid.py after a crash.
# Finished runs are skipped by run_grid.py, so a restart resumes the grid (an interrupted run starts over).
#
#   tmux new -s grid
#   scripts/muon/wait_and_run.sh 2>&1 | tee -a grid.log                       # whole grid, wandb offline
#   scripts/muon/wait_and_run.sh --densities 0.25 --batch_sizes 512 2>&1 | tee -a grid.log   # pilot
#
# Only GPUs visible to torch count (nvtop / nvidia-smi can show GPUs CUDA here cannot use): scripts/muon/gpu_free.py
# A run that dies with CUDA OOM is re-queued by run_grid.py (no retry used up).
# Each run grabs RESERVE_GB of GPU memory as its very first step (kept in the PyTorch cache) so nobody takes it.
# Env: RESERVE_GB (60)  MICRO (64 = sequences per forward; B is reached by accumulation)  SLOTS (1 = runs at a time)  GPU_POLL_S (2)  CONDA_ENV (frugal)  RETRY_S (60)  MAX_RETRIES (20)
#      WANDB_ARGS ("--wandb": online, to the host saved by `wandb login --host=...` or $WANDB_BASE_URL;
#                  falls back to offline if the host is unreachable; "--wandb --wandb_offline" = always offline;
#                  "" = no wandb)
# Upload offline runs later:  wandb sync wandb/offline-run-*
set -u
SLOTS=${SLOTS:-1}
GPU_POLL_S=${GPU_POLL_S:-2}
RESERVE_GB=${RESERVE_GB:-60}
MICRO=${MICRO:-64}
CONDA_ENV=${CONDA_ENV:-frugal}
RETRY_S=${RETRY_S:-60}
MAX_RETRIES=${MAX_RETRIES:-20}
WANDB_ARGS=${WANDB_ARGS---wandb}   # online to the host of `wandb login --host=...`; auto offline if unreachable

cd "$(dirname "$0")/../.." || exit 1
if [ -f ~/miniconda3/etc/profile.d/conda.sh ]; then
    source ~/miniconda3/etc/profile.d/conda.sh
    conda activate "$CONDA_ENV" || { echo "cannot activate conda env $CONDA_ENV"; exit 1; }
fi
unset CUDA_VISIBLE_DEVICES   # GPU ids = torch indices (nvidia-smi may list GPUs that CUDA here cannot use)

ts() { date '+%F %T'; }


tries=0
while true; do
    echo "[$(ts)] starting run_grid.py (attempt $((tries + 1))): each run waits for any GPU with ${RESERVE_GB} GB free, "\
"polling every ${GPU_POLL_S}s, and grabs it immediately"
    # shellcheck disable=SC2086
    python scripts/muon/run_grid.py --gpus any --slots "$SLOTS" --gpu_poll_s "$GPU_POLL_S" \
        --reserve_gpu_gb "$RESERVE_GB" --micro_batch_size "$MICRO" $WANDB_ARGS "$@"
    code=$?
    if [ $code -eq 0 ]; then
        echo "[$(ts)] grid finished"
        exit 0
    fi
    tries=$((tries + 1))
    if [ $tries -ge "$MAX_RETRIES" ]; then
        echo "[$(ts)] run_grid.py failed $tries times (last code $code), giving up; see results/logs/"
        exit $code
    fi
    echo "[$(ts)] run_grid.py exited with code $code, retry in ${RETRY_S}s ($tries/$MAX_RETRIES)"
    sleep "$RETRY_S"
done
