# torchrun --nproc_per_node=4 scripts/train_vat.py \
#     --data_path /home/kong/dataset/videoattentiontarget \
#     --model gazelle_ms_dinov2_vitl14_inout \
#     --init_ckpt /home/kong/ylq/gazelle_temp/experiments/train_gazelle_vitl_gazefollow_ms_SpatialWeight_di+en/2026-03-16_20-29-59/epoch_14.pt \
#     --exp_name train_gazelle_vitl_vat_ms_SpatialWeight_di+en \
#     --accumulation_steps 1 \
#     --batch_size 64 \
#     --gaze_dir_lambda 0 \
#     --scale_dir_lambda 0 \
#     --entropy_lambda 0 \
#     --diversity_lambda 0

# torchrun --nproc_per_node=4 scripts/train_vat.py \
#     --data_path /home/kong/dataset/videoattentiontarget \
#     --model gazelle_mst_dinov2_vitl14_inout \
#     --init_ckpt /home/kong/ylq/gazelle_temp/experiments/train_gazelle_vitl_gazefollow_ms_SpatialWeight/2026-03-13_15-51-29/epoch_14.pt \
#     --exp_name train_gazelle_vitl_vat_mst_SpatialWeight_adaptivesigma_1of1 \
#     --accumulation_steps 4 \
#     --batch_size 16 \
#     --balanced_sampling \
#     --max_epochs 16


# torchrun --nproc_per_node=4 scripts/train_vattemp.py \
#     --data_path /home/kong/dataset/videoattentiontarget \
#     --model gazelle_mst_dinov2_vitl14_inout \
#     --init_model gazelle_ms_dinov2_vitl14 \
#      --exp_name train_gazelle_vitl \
#     --init_ckpt /home/kong/ylq/gazelle_temp/experiments/train_gazelle_vitl_gazefollow_ms_SpatialWeight/2026-03-13_15-51-29/epoch_14.pt \
#     --accumulation_steps 4 \
#     --batch_size 16 \
#     --max_epochs 16 \

torchrun --nproc_per_node=4 scripts/train_vattemp.py \
    --data_path /home/kong/dataset/videoattentiontarget \
    --model gazelle_mst_dinov2_vitb14_inout \
    --init_model gazelle_ms_dinov2_vitb14 \
     --exp_name train_gazelle_vitb_vat \
    --init_ckpt /home/kong/ylq/gazelle_temp/experiments/train_gazelle_vitb_gazefollow/2026-03-30_13-20-36/epoch_14.pt \
    --accumulation_steps 4 \
    --batch_size 16 \
    --max_epochs 16 \


