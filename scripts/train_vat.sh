torchrun --nproc_per_node=6 scripts/train_vat.py \
    --data_path /home/kong/dataset/videoattentiontarget \
    --model gazelle_dinov2_vitb14_inout \
    --init_ckpt /home/kong/ylq/gazelle_temp/checkpoints/gazelle_dinov2_vitb14.pt \
    --exp_name train_gazelle_vitb_vat_heatmapmamba \
    --accumulation_steps 1 \
    --batch_size 64