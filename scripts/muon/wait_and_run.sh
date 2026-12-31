#!/usr/bin/env bash
# Wait for a GPU with >= NEED_MB free memory, run the grid on it, restart after a crash.
# Finished runs are skipped by run_grid.py, so a restart resumes the grid (an interrupted run starts over).
#
#   tmux new -s grid
#   scripts/muon/wait_and_run.sh 2>&1 | tee -a grid.log                       # whole grid, wandb offline
#   scripts/muon/wait_and_run.sh --densities 0.25 --batch_sizes 512 2>&1 | tee -a grid.log   # pilot
#
# GPU choice: torch.cuda.mem_get_info via scripts/muon/gpu_free.py (nvidia-smi can show GPUs CUDA cannot use).
# A run that dies with CUDA OOM is re-queued by run_grid.py (no retry used up).
# Each run grabs RESERVE_GB of GPU memory as its very first step (kept in the PyTorch cache) so nobody takes it.
# Env: RESERVE_GB (75)  NEED_MB (80000)  CONDA_ENV (frugal)  POLL_S (60)  RETRY_S (60)  MAX_RETRIES (20)
#      WANDB_ARGS ("--wandb --wandb_offline"; set to "" to disable wandb)
# Upload offline wandb runs later from a machine with access:  wandb sync wandb/offline-run-*
set -u
NEED_MB=${NEED_MB:-80000}
RESERVE_GB=${RESERVE_GB:-75}
CONDA_ENV=${CONDA_ENV:-frugal}
POLL_S=${POLL_S:-60}
RETRY_S=${RETRY_S:-60}
MAX_RETRIES=${MAX_RETRIES:-20}
WANDB_ARGS=${WANDB_ARGS---wandb --wandb_offline}

cd "$(dirname "$0")/../.." || exit 1
if [ -f ~/miniconda3/etc/profile.d/conda.sh ]; then
    source ~/miniconda3/etc/profile.d/conda.sh
    conda activate "$CONDA_ENV" || { echo "cannot activate conda env $CONDA_ENV"; exit 1; }
fi
unset CUDA_VISIBLE_DEVICES   # GPU ids = torch indices (nvidia-smi may list GPUs that CUDA here cannot use)

ts() { date '+%F %T'; }

pick_gpu() {   # torch index of the GPU with the most free memory, if it has >= NEED_MB
    python scripts/muon/gpu_free.py --best 2>/dev/null | awk -v need="$NEED_MB" '$2 >= need { print $1 }'
}

tries=0
while true; do
    GPU=$(pick_gpu)
    if [ -z "$GPU" ]; then
        echo "[$(ts)] no torch-visible GPU with >= ${NEED_MB} MB free (idx free_MB total_MB below), waiting ${POLL_S}s"
        python scripts/muon/gpu_free.py 2>&1 | sed 's/^/    /'
        sleep "$POLL_S"
        continue
    fi
    echo "[$(ts)] GPU $GPU has enough memory, starting run_grid.py (attempt $((tries + 1)))"
    # shellcheck disable=SC2086
    python scripts/muon/run_grid.py --gpus "$GPU" --need_mb "$NEED_MB" --reserve_gpu_gb "$RESERVE_GB" $WANDB_ARGS "$@"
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
