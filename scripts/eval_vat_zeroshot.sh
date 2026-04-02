#!/bin/bash

# Zero-shot VAT evaluation using GazeFollow-trained weights
# Usage: bash scripts/eval_vat_zeroshot.sh

# ---- vitl multi-scale (GazeFollow) ----
python scripts/eval_vat_zeroshot.py \
    --data_path /home/kong/dataset/videoattentiontarget \
    --model gazelle_ms_dinov2_vitb14 \
    --ckpt /home/kong/ylq/gazelle_temp/experiments/train_gazelle_vitb_gazefollow/2026-03-30_13-20-36/epoch_14.pt \
    --batch_size 128 \
    --split test

# ---- vitl vanilla (GazeFollow) ----
# python scripts/eval_vat_zeroshot.py \
#     --data_path /home/kong/dataset/videoattentiontarget \
#     --model gazelle_dinov2_vitl14 \
#     --ckpt /home/kong/ylq/gazelle_temp/saved_weights/vitl/gazefollow/epoch_14.pt \
#     --batch_size 64 \
#     --split test
