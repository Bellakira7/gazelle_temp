# torchrun --nproc_per_node=3 --master_port=29501 scripts/train_gazefollow.py \
#     --data_path /home/kong/dataset/gazefollow \
#     --model gazelle_ms_dinov2_vitl14 \
#     --exp_name train_gazelle_vitl_gazefollow_ms_SpatialWeight \
#     --accumulation_steps 1 \
#     --batch_size 64

    torchrun --nproc_per_node=4 --master_port=29501 scripts/train_gazefollow.py \
    --data_path /home/kong/dataset/gazefollow \
    --model gazelle_ms_dinov2_vitl14 \
    --exp_name train_gazelle_vitl_gazefollow_ms_SpatialWeight_di+en \
    --accumulation_steps 1 \
    --batch_size 64 \
    --gaze_dir_lambda 0 \
    --scale_dir_lambda 0