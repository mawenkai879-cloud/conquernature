#!/bin/bash
# Full model launch script (config = "wo/ccl": WITH Rematch, WITH Token Selection, no CCL)
# This is the best-performing configuration from the COCO ablation study.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"
root_dir=/path/to/coco-images   # TODO: set this to your local COCO images directory
tau=0.015
margin=0.1
ccl_weight=0.0       # No CCL
rematch_weight=0.5   # WITH Rematch
select_ratio=0.3     # WITH Token Selection
loss=TAL
DATASET_NAME=COCO
EVAL_MODE=${1:-1k}   # Pass "5k" or "1k" as argument, default 1k

EXP_NAME=CONQUER_COCO_Full
LOSS_TAG=${loss}+Full_sr${select_ratio}_tau${tau}_margin${margin}
OUTPUT_DIR=run_logs

# Auto-resume: find latest checkpoint from previous run
RESUME_ARGS=""
if [ "$EVAL_MODE" = "1k" ]; then
    LATEST_CKPT=$(find "$PROJECT_DIR/$OUTPUT_DIR/COCO/" -path "*${EXP_NAME}*" -name "checkpoint_epoch_*.pth" 2>/dev/null | sort -t_ -k3 -n | tail -1)
    if [ -n "$LATEST_CKPT" ]; then
        RESUME_DIR=$(dirname "$LATEST_CKPT")
        echo "[AUTO-RESUME] Found checkpoint: $LATEST_CKPT"
        RESUME_ARGS="--resume --resume_ckpt_file $LATEST_CKPT --output_dir $RESUME_DIR"
    fi
fi

CUDA_VISIBLE_DEVICES=0,1,2,3 \
    torchrun \
    --nproc_per_node=4 \
    --master_port=29513 \
    train.py \
    --name $EXP_NAME \
    --img_aug \
    --txt_aug \
    --batch_size 768 \
    --select_ratio $select_ratio \
    --tau $tau \
    --root_dir $root_dir \
    --output_dir $OUTPUT_DIR \
    --margin $margin \
    --dataset_name $DATASET_NAME \
    --coco_eval_mode $EVAL_MODE \
    --loss_names $LOSS_TAG \
    --num_epoch 60 \
    --num_workers 16 \
    --ccl_weight $ccl_weight \
    --rematch_weight $rematch_weight \
    $RESUME_ARGS
