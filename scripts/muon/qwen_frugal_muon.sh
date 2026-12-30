#!/bin/bash
# FRUGAL-Muon pretraining of a small Qwen on C4 (en), seq 256.
# Usage: LMO=split DENSITY=0.25 BS=512 LR=3e-5 bash scripts/muon/qwen_frugal_muon.sh
# Grid: DENSITY in {0.05,0.1,0.25,0.5,1.0} x BS in {128,256,512,1024} x LMO in {split,shared}
#       at equal tokens (MAX_TOKENS fixed, num steps = MAX_TOKENS / (BS * 256)).
LMO=${LMO:-split}
DENSITY=${DENSITY:-0.25}
BS=${BS:-512}
LR=${LR:-$([ "$LMO" = split ] && echo 3e-5 || echo 5e-5)}
MICRO_BS=${MICRO_BS:-128}
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B}
MAX_TOKENS=${MAX_TOKENS:-1B}
SEED=${SEED:-0}
NAME=qwen-${LMO}-p${DENSITY}-B${BS}-lr${LR}-s${SEED}

torchrun --standalone --nproc_per_node ${NGPU:-1} torchrun_main.py \
    --model_name_or_path $MODEL \
    --optimizer frugal_muon \
    --lmo $LMO \
    --density $DENSITY \
    --update_gap 200 \
    --reset_statistics \
    --proj_type svd \
    --muon_momentum 0.95 \
    --muon_scale moonlight \
    --lr $LR \
    --weight_decay 0.0 \
    --total_batch_size $BS \
    --batch_size $MICRO_BS \
    --max_length 256 \
    --max_train_tokens $MAX_TOKENS \
    --scheduler cosine \
    --warmup_ratio 0.1 \
    --eval_every_tokens 25M \
    --eval_tokens 10M \
    --eval_at_start \
    --run_final_eval \
    --eval_batch_size $MICRO_BS \
    --save_every 1000000000 \
    --save_dir_prefix muon \
    --wandb_name_prefix $NAME \
    --metrics_file results/${NAME}.jsonl \
    --seed $SEED \
    --dtype fp32 --amp \
    --single_gpu
