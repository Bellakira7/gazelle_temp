import os
import re
import argparse
import matplotlib.pyplot as plt
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log_dir', type=str, required=True, help='日志文件夹路径')
    return parser.parse_args()

def extract_metrics(log_dir):
    epochs = []
    aucs = []
    l2s = []
    aps = []

    # 匹配文件名中的数字，例如 epoch_7_result.txt -> 7
    file_list = [f for f in os.listdir(log_dir) if f.endswith('_result.txt')]
    # 按数值排序，防止 epoch_10 排在 epoch_2 前面
    file_list.sort(key=lambda x: int(re.findall(r'\d+', x)[0]))
    
    for file_name in file_list:
        epoch_num = int(re.findall(r'\d+', file_name)[0])
        file_path = os.path.join(log_dir, file_name)
        
        with open(file_path, 'r') as f:
            content = f.read()
            
            # 🚀 核心修改：分别匹配每一个指标，不受换行符影响
            # 使用 re.search 分别查找 AUC, Avg L2, 和 Inout AP
            auc_match = re.search(r"AUC:\s*([\d\.]+)", content)
            l2_match = re.search(r"Avg L2:\s*([\d\.]+)", content)
            ap_match = re.search(r"Inout AP:\s*([\d\.]+)", content)
            
            if auc_match and l2_match and ap_match:
                epochs.append(epoch_num)
                aucs.append(float(auc_match.group(1)))
                l2s.append(float(l2_match.group(1)))
                aps.append(float(ap_match.group(1)))
            else:
                print(f"⚠️ 警告: 文件 {file_name} 中未找到完整指标，已跳过。")

    return np.array(epochs), np.array(aucs), np.array(l2s), np.array(aps)

def plot_metrics(epochs, aucs, l2s, aps, save_dir):
    # 创建画布，设置学术风格
    plt.style.use('seaborn-v0_8-paper') 
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

    # 子图 1: AUC 和 Inout AP (越大越好)
    ax1.plot(epochs, aucs, 'o-', label='Gaze AUC', color='#1f77b4', linewidth=2)
    ax1.plot(epochs, aps, 's--', label='Inout AP', color='#2ca02c', linewidth=2)
    ax1.set_title('Gaze Estimation Performance (Higher is Better)', fontsize=14)
    ax1.set_ylabel('Metric Score', fontsize=12)
    ax1.legend(loc='lower right')
    ax1.grid(True, linestyle='--', alpha=0.7)

    # 子图 2: Avg L2 Error (越小越好)
    ax2.plot(epochs, l2s, 'd-', label='Avg L2 Error', color='#d62728', linewidth=2)
    ax2.set_title('Localization Error (Lower is Better)', fontsize=14)
    ax2.set_xlabel('Training Epoch', fontsize=12)
    ax2.set_ylabel('L2 Distance', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plot_path = os.path.join(save_dir, 'evaluation_curves.png')
    plt.savefig(plot_path, dpi=300)
    print(f"📈 可视化图表已保存至: {plot_path}")

def main():
    args = parse_args()
    epochs, aucs, l2s, aps = extract_metrics(args.log_dir)

    if len(epochs) == 0:
        print("❌ 错误: 未发现有效的评估数据！请检查日志文件格式或路径。")
        return

    # 找出最优结果
    best_idx = np.argmax(aucs)
    print("\n" + "⭐" * 20)
    print(f"🏆 最佳性能 Epoch: {epochs[best_idx]}")
    print(f"   🔹 AUC:      {aucs[best_idx]:.6f}")
    print(f"   🔹 Avg L2:   {l2s[best_idx]:.6f}")
    print(f"   🔹 Inout AP: {aps[best_idx]:.6f}")
    print("⭐" * 20 + "\n")

    # 绘图
    plot_metrics(epochs, aucs, l2s, aps, args.log_dir)

if __name__ == "__main__":
    main()