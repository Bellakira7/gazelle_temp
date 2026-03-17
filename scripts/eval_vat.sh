# #!/bin/bash

# # 1. 检查命令行参数
# if [ -z "$1" ]; then
#     echo "使用方法: ./eval_all_multi_gpu.sh [权重目录路径] [可选: GPU列表，默认 0,1,2,3,4,5,6,7]"
#     echo "示例: ./eval_all_multi_gpu.sh ./experiments/exp1 0,1,2,3"
#     exit 1
# fi

# CKPT_DIR=$(readlink -f "$1")

# # 2. 解析 GPU 列表 (如果没传参数 $2，默认使用 8 张卡)
# GPU_STR=${2:-"0,1,2,3,4,5,6,7"}
# # 将逗号分隔的字符串转为数组
# IFS=',' read -ra GPUS <<< "$GPU_STR"
# NUM_GPUS=${#GPUS[@]}

# # 3. 设置日志目录
# SUB_PATH=$(echo "$CKPT_DIR" | rev | cut -d'/' -f1,2 | rev)
# SAVE_DIR="./eval_logs/$SUB_PATH"
# mkdir -p "$SAVE_DIR"

# echo "------------------------------------------------"
# echo "📂 权重目录: $CKPT_DIR"
# echo "🖥️  可用 GPU: ${GPUS[*]} (共 $NUM_GPUS 张)"
# echo "------------------------------------------------"

# # 4. 开始遍历执行
# i=0 # 任务计数器
# for file in $(ls $CKPT_DIR/epoch_*.pt | sort -V); do
#     tag=$(basename "$file" .pt)
    
#     # 取余数计算当前任务分配到哪张 GPU
#     gpu_idx=$(( i % NUM_GPUS ))
#     gpu_id=${GPUS[$gpu_idx]}

#     echo "[$(date +%T)] 🚀 分配 $tag 到 GPU $gpu_id (后台运行) ..."

#     # 使用 CUDA_VISIBLE_DEVICES 限制该进程只看到指定的 GPU，并在末尾加 & 让其后台运行
#     CUDA_VISIBLE_DEVICES=$gpu_id python scripts/eval_vat.py \
#         --data_path /home/kong/dataset/videoattentiontarget \
#         --model_name gazelle_dinov2_vitb14_inout \
#         --ckpt_path "$file" \
#         --fusion_type residual \
#         --batch_size 64 > "$SAVE_DIR/${tag}_result.txt" 2>&1 &

#     # 计数器加 1
#     i=$((i + 1))

#     # 如果派发的任务数达到了 GPU 数量，就等待这一批全部完成
#     if (( i % NUM_GPUS == 0 )); then
#         echo "⏳ 已派发 $NUM_GPUS 个任务，等待该批次执行完毕..."
#         wait
#         echo "✅ 批次完成！"
#         echo "------------------------------------------------"
#     fi
# done

# # 捕捉最后一批可能不满 NUM_GPUS 的任务
# wait 

# echo "🎉 所有评估任务已经全部执行完毕！"
# echo "------------------------------------------------"

# # =========================================================
# # 📊 调用 Python 脚本进行数据汇总和可视化
# # =========================================================
# echo "正在生成可视化图表..."
# python scripts/vis_eval.py --log_dir "$SAVE_DIR"

# python scripts/eval_vattemp.py \
#     --data_path /home/kong/dataset/videoattentiontarget \
#     --model gazelle_mst_dinov2_vitl14_inout \
#     --ckpt /home/kong/ylq/gazelle_temp/experiments/train_gazelle_vitl_vat_mst_SpatialWeight/2026-03-14_03-35-32/epoch_7.pt \
#     --batch_size 64 \

python scripts/eval_vat.py \
    --data_path /home/kong/dataset/videoattentiontarget \
    --model gazelle_ms_dinov2_vitl14_inout \
    --ckpt /home/kong/ylq/gazelle_temp/experiments/train_gazelle_vitl_vat_ms_SpatialWeight/2026-03-13_23-52-55/epoch_7.pt \
    --batch_size 64 \