# python scripts/eval_vat.py \
#     --data_path /home/kong/dataset/videoattentiontarget \
#     --model_name gazelle_dinov2_vitb14_inout \
#     --ckpt_path /home/kong/ylq/gazelle-main/experiments/train_gazelle_vitb_vat/2026-03-05_23-05-32/epoch_7.pt \
#     --batch_size 64
#!/bin/bash

# ... [前面的路径检查和创建 SAVE_DIR 的逻辑保持不变] ...
if [ -z "$1" ]; then
    echo "使用方法: ./eval_all.sh [权重路径]"
    exit 1
fi
CKPT_DIR=$(readlink -f "$1")
SUB_PATH=$(echo "$CKPT_DIR" | rev | cut -d'/' -f1,2 | rev)
SAVE_DIR="./eval_logs/$SUB_PATH"
mkdir -p "$SAVE_DIR"

# 开始遍历执行
for file in $(ls $CKPT_DIR/epoch_*.pt | sort -V); do
    tag=$(basename "$file" .pt)
    echo "[$(date +%T)] 正在测试 $tag ..."

    python scripts/eval_baseline.py \
        --data_path /home/kong/dataset/videoattentiontarget \
        --model_name gazelle_dinov2_vitb14_inout \
        --ckpt_path "$file" \
        --batch_size 512 > "$SAVE_DIR/${tag}_result.txt" 2>&1

    echo "完成 $tag"
    tail -n 2 "$SAVE_DIR/${tag}_result.txt"
    echo "------------------------------------------------"
done

# =========================================================
# 🚀 新增：调用 Python 脚本进行数据汇总和可视化
# =========================================================
echo "所有评估完成，正在生成可视化图表..."
python scripts/vis_eval.py --log_dir "$SAVE_DIR"