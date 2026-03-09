torchrun --nproc_per_node=6 scripts/train_vat.py \
    --data_path /home/kong/dataset/videoattentiontarget \
    --model gazelle_dinov2_vitb14_inout \
    --init_ckpt /home/kong/ylq/gazelle-main/checkpoints/gazelle_dinov2_vitb14.pt \
    --exp_name train_gazelle_vitb_vat_temp_residual \
    --fusion_type residual \
    --accumulation_steps 8 \
    --batch_size 8