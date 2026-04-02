# torchrun --nproc_per_node=3 --master_port=29501 scripts/train_gazefollow.py \
#     --data_path /home/kong/dataset/gazefollow \
#     --model gazelle_ms_dinov2_vitl14 \
#     --exp_name train_gazelle_vitl_gazefollow_ms_SpatialWeight \
#     --accumulation_steps 1 \
#     --batch_size 64

    torchrun --nproc_per_node=8 --master_port=29501 scripts/train_gazefollow.py \
    --data_path /home/kong/dataset/gazefollow \
    --model gazelle_ms_dinov2_vitb14 \
    --exp_name train_gazelle_vitb_woadaptive_sigma_gazefollow \
    --accumulation_steps 1 \
    --batch_size 64 \
    --entropy_lambda 0 \
    --diversity_lambda 0 \
    --gaze_dir_lambda 0 \
    --scale_dir_lambda 0\
    # --resume '/home/kong/ylq/gazelle_temp/experiments/train_gazelle_vitb_gazefollow/2026-03-30_13-20-36' \
    # --gaze_dir_lambda 0 \
    # --focal_heatmap_gamma 0 \


    # torchrun --nproc_per_node=8 --master_port=29501 scripts/train_gazefollow.py \
    # --data_path /home/kong/dataset/gazefollow \
    # --model gazelle_dinov2_vitl14 \
    # --exp_name train_gazelle_vitl_gazefollow \
    # --accumulation_steps 1 \
    # --batch_size 64 \
    # --gaze_dir_lambda 0 \
    # --scale_dir_lambda 0 \
    # --entropy_lambda 0 \
    # --diversity_lambda 0
