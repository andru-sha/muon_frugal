#!/usr/bin/env bash
# Wait for a GPU with >= NEED_MB free memory, run the grid on it, restart after a crash.
# Finished runs are skipped by run_grid.py, so a restart resumes the grid (an interrupted run starts over).
#
#   tmux new -s grid
#   scripts/muon/wait_and_run.sh 2>&1 | tee -a grid.log                       # whole grid, wandb offline
#   scripts/muon/wait_and_run.sh --densities 0.25 --batch_sizes 512 2>&1 | tee -a grid.log   # pilot
#
# Env: NEED_MB (80000)  CONDA_ENV (frugal)  POLL_S (60)  RETRY_S (60)  MAX_RETRIES (20)
#      WANDB_ARGS ("--wandb --wandb_offline"; set to "" to disable wandb)
# Upload offline wandb runs later from a machine with access:  wandb sync wandb/offline-run-*
set -u
NEED_MB=${NEED_MB:-80000}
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
unset CUDA_VISIBLE_DEVICES          # GPU ids as in nvidia-smi
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # make CUDA/torch numbering match nvidia-smi (default is FASTEST_FIRST)

ts() { date '+%F %T'; }

pick_gpu() {
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
        awk -F', *' -v need="$NEED_MB" '$2 >= need { print $1; exit }'
}

tries=0
while true; do
    GPU=$(pick_gpu)
    if [ -z "$GPU" ]; then
        echo "[$(ts)] no GPU with >= ${NEED_MB} MB free, waiting ${POLL_S}s"
        nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv,noheader
        sleep "$POLL_S"
        continue
    fi
    echo "[$(ts)] GPU $GPU has enough memory, starting run_grid.py (attempt $((tries + 1)))"
    # shellcheck disable=SC2086
    python scripts/muon/run_grid.py --gpus "$GPU" --need_mb "$NEED_MB" $WANDB_ARGS "$@"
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
