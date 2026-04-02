# 时序模型: 从 VAT 时序 checkpoint 继续微调 (推荐)
torchrun --nproc_per_node=4 scripts/train_childplay.py \
    --model gazelle_mst_dinov2_vitb14_inout \
    --init_model gazelle_mst_dinov2_vitb14_inout \
    --init_ckpt /home/kong/ylq/gazelle_temp/experiments/train_gazelle_vitb_vat/2026-04-01_20-20-57/epoch_12.pt\
    --data_path /home/kong/dataset/ChildPlay-gaze \
    --accumulation_steps 4 \
    --batch_size 16 \
    --max_epochs 20 \

# 静态模型: 从 VAT 静态 checkpoint 微调
# torchrun --nproc_per_node=8 scripts/train_childplay.py \
#     --model gazelle_ms_dinov2_vitl14_inout \

#     --init_model gazelle_ms_dinov2_vitl14 \
#     --init_ckpt /home/kong/ylq/gazelle_temp/experiments/train_gazelle_vitl_gazefollow_ms_SpatialWeight/2026-03-13_15-51-29/epoch_14.pt \
#     --data_path /home/kong/dataset/ChildPlay-gaze \
#     --accumulation_steps 1 \
#     --batch_size 64 \
#     --max_epochs 3 \
#     --static \
#     --exp_name train_childplay_static \
    