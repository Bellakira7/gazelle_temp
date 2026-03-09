torchrun --nproc_per_node=6 --master_port=29506 scripts/train_baseline.py \
    --data_path /home/kong/dataset/videoattentiontarget \
    --model gazelle_dinov2_vitb14_inout \
    --init_ckpt /home/kong/ylq/gazelle-main/checkpoints/gazelle_dinov2_vitb14.pt \
    --exp_name train_gazelle_vitb_vat