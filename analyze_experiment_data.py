"""
实验数据分析脚本
分析路径价值决策实验的行为数据
"""

import json
import os
import sys
from typing import List, Dict
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


class ExperimentDataAnalyzer:
    """实验数据分析器"""

    def __init__(self, data_file: str):
        self.data_file = data_file
        self.data = self._load_data()
        self.trials = self.data['trials']

    def _load_data(self) -> Dict:
        """加载数据文件"""
        with open(self.data_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    def analyze_all(self):
        """执行所有分析"""
        print("=" * 70)
        print(f"实验数据分析报告")
        print(f"被试编号: {self.data['subject_id']}")
        print(f"实验时间: {self.data['timestamp']}")
        print(f"试次数量: {len(self.trials)}")
        print("=" * 70)
        print()

        self.analyze_performance()
        self.analyze_reaction_time()
        self.analyze_exploration_strategy()
        self.analyze_decision_pattern()

        # 生成图表
        self.plot_learning_curve()
        self.plot_exploration_heatmap()
        self.plot_rt_distribution()

        print("\n" + "=" * 70)
        print("分析完成！图表已保存。")
        print("=" * 70)

    def analyze_performance(self):
        """分析整体表现"""
        print("【整体表现分析】")
        print("-" * 70)

        total_trials = len(self.trials)
        correct_trials = sum(1 for t in self.trials if t['is_correct'])
        accuracy = (correct_trials / total_trials) * 100 if total_trials > 0 else 0

        print(f"总试次数: {total_trials}")
        print(f"正确试次数: {correct_trials}")
        print(f"正确率: {accuracy:.2f}%")
        print()

        # 按路径分析
        path_choices = [t['response'] for t in self.trials if t['response'] is not None]
        if path_choices:
            print("路径选择分布:")
            for i in range(4):
                count = path_choices.count(i)
                percentage = (count / len(path_choices)) * 100
                print(f"  路径 {i+1}: {count} 次 ({percentage:.1f}%)")
        print()

    def analyze_reaction_time(self):
        """分析反应时"""
        print("【反应时分析】")
        print("-" * 70)

        rts = [t['reaction_time'] for t in self.trials if t['reaction_time'] is not None]

        if rts:
            print(f"平均反应时: {np.mean(rts):.0f} ms")
            print(f"中位数反应时: {np.median(rts):.0f} ms")
            print(f"标准差: {np.std(rts):.0f} ms")
            print(f"最短反应时: {min(rts):.0f} ms")
            print(f"最长反应时: {max(rts):.0f} ms")

            # 正确vs错误的反应时
            correct_rts = [t['reaction_time'] for t in self.trials
                          if t['reaction_time'] is not None and t['is_correct']]
            incorrect_rts = [t['reaction_time'] for t in self.trials
                            if t['reaction_time'] is not None and not t['is_correct']]

            if correct_rts:
                print(f"\n正确试次平均RT: {np.mean(correct_rts):.0f} ms")
            if incorrect_rts:
                print(f"错误试次平均RT: {np.mean(incorrect_rts):.0f} ms")
        print()

    def analyze_exploration_strategy(self):
        """分析探索策略"""
        print("【探索策略分析】")
        print("-" * 70)

        # 揭示数量统计
        reveal_counts = [len(t['reveals']) for t in self.trials]
        node_reveals = [sum(1 for r in t['reveals'] if r['type'] == 'node')
                       for t in self.trials]
        conn_reveals = [sum(1 for r in t['reveals'] if r['type'] == 'connection')
                       for t in self.trials]

        print(f"平均揭示总数: {np.mean(reveal_counts):.1f}")
        print(f"平均揭示节点数: {np.mean(node_reveals):.1f} / 18")
        print(f"平均揭示连接数: {np.mean(conn_reveals):.1f} / 20")
        print()

        # 探索效率：揭示数量与正确率的关系
        correct_reveals = [len(t['reveals']) for t in self.trials if t['is_correct']]
        incorrect_reveals = [len(t['reveals']) for t in self.trials if not t['is_correct']]

        if correct_reveals:
            print(f"正确试次平均揭示数: {np.mean(correct_reveals):.1f}")
        if incorrect_reveals:
            print(f"错误试次平均揭示数: {np.mean(incorrect_reveals):.1f}")
        print()

        # 探索时间利用率
        exploration_times = [t['exploration_time'] for t in self.trials]
        print(f"平均探索时间: {np.mean(exploration_times):.0f} ms")
        print()

    def analyze_decision_pattern(self):
        """分析决策模式"""
        print("【决策模式分析】")
        print("-" * 70)

        # 分析揭示顺序：是否系统性探索
        for trial_idx, trial in enumerate(self.trials[:3]):  # 只分析前3个试次作为示例
            print(f"\n试次 {trial_idx + 1} 揭示顺序:")
            reveals = trial['reveals'][:10]  # 只显示前10个
            for i, reveal in enumerate(reveals):
                print(f"  {i+1}. {reveal['type']:10s} ID={reveal['id']:2d}")

        print()

        # 分析是否优先探索某些层级
        layer_reveal_order = []
        for trial in self.trials:
            node_reveals = [r for r in trial['reveals'] if r['type'] == 'node']
            if node_reveals:
                # 获取节点的层级信息
                node_dict = {n['id']: n['layer'] for n in trial['nodes']}
                layers = [node_dict.get(r['id'], -1) for r in node_reveals]
                layer_reveal_order.append(layers)

        print("\n探索层级倾向（前5个揭示的节点）:")
        if layer_reveal_order:
            first_5_layers = [layers[:5] for layers in layer_reveal_order if len(layers) >= 5]
            if first_5_layers:
                avg_layers = np.mean(first_5_layers, axis=0)
                print(f"  平均层级序列: {[f'{l:.1f}' for l in avg_layers]}")
                print("  (层级0=起点, 层级6=终点)")
        print()

    def plot_learning_curve(self):
        """绘制学习曲线"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # 正确率曲线（滑动窗口）
        window_size = 5
        is_correct = [1 if t['is_correct'] else 0 for t in self.trials]

        if len(is_correct) >= window_size:
            moving_avg = np.convolve(is_correct, np.ones(window_size)/window_size, mode='valid')
            ax1.plot(range(window_size, len(is_correct)+1), moving_avg, 'b-', linewidth=2)
            ax1.axhline(y=0.5, color='r', linestyle='--', label='Chance level')
            ax1.set_xlabel('Trial Number', fontsize=12)
            ax1.set_ylabel('Accuracy (Moving Average)', fontsize=12)
            ax1.set_title(f'Learning Curve (Window={window_size})', fontsize=14)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.set_ylim([0, 1.1])

        # 反应时曲线
        trial_numbers = [t['trial_number'] for t in self.trials if t['reaction_time'] is not None]
        rts = [t['reaction_time'] for t in self.trials if t['reaction_time'] is not None]

        ax2.scatter(trial_numbers, rts, alpha=0.5, s=50)
        ax2.plot(trial_numbers, rts, 'b-', alpha=0.3)

        # 添加趋势线
        if len(trial_numbers) > 1:
            z = np.polyfit(trial_numbers, rts, 1)
            p = np.poly1d(z)
            ax2.plot(trial_numbers, p(trial_numbers), "r--", linewidth=2, label='Trend')

        ax2.set_xlabel('Trial Number', fontsize=12)
        ax2.set_ylabel('Reaction Time (ms)', fontsize=12)
        ax2.set_title('Reaction Time Trend', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        output_file = f"analysis_{self.data['subject_id']}_learning.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"学习曲线已保存: {output_file}")
        plt.close()

    def plot_exploration_heatmap(self):
        """绘制探索热力图（节点揭示频率）"""
        # 统计每个节点被揭示的频率
        node_reveal_counts = {i: 0 for i in range(1, 19)}

        for trial in self.trials:
            revealed_nodes = [r['id'] for r in trial['reveals'] if r['type'] == 'node']
            for node_id in revealed_nodes:
                if node_id in node_reveal_counts:
                    node_reveal_counts[node_id] += 1

        # 按层级组织数据
        layer_structure = [
            [1],
            [2, 3],
            [4, 5, 6, 7],
            [8, 9, 10, 11],
            [12, 13, 14, 15],
            [16, 17],
            [18]
        ]

        fig, ax = plt.subplots(figsize=(12, 8))

        max_count = max(node_reveal_counts.values()) if node_reveal_counts else 1

        y_pos = 0
        for layer_idx, layer_nodes in enumerate(layer_structure):
            x_spacing = 1.5 if len(layer_nodes) > 1 else 0
            x_start = -(len(layer_nodes) - 1) * x_spacing / 2

            for i, node_id in enumerate(layer_nodes):
                x = x_start + i * x_spacing
                count = node_reveal_counts.get(node_id, 0)
                color_intensity = count / max_count if max_count > 0 else 0

                # 绘制节点
                circle = plt.Circle((x, y_pos), 0.4, color=plt.cm.YlOrRd(color_intensity),
                                  ec='black', linewidth=2)
                ax.add_patch(circle)

                # 添加标签
                ax.text(x, y_pos, f"{node_id}\n({count})",
                       ha='center', va='center', fontsize=10, fontweight='bold')

            y_pos -= 2

        ax.set_xlim(-6, 6)
        ax.set_ylim(y_pos - 1, 1)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title('Node Exploration Heatmap\n(Number = Reveal Count)', fontsize=16, pad=20)

        # 添加颜色条
        sm = plt.cm.ScalarMappable(cmap=plt.cm.YlOrRd,
                                  norm=plt.Normalize(vmin=0, vmax=max_count))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Reveal Frequency', fontsize=12)

        plt.tight_layout()
        output_file = f"analysis_{self.data['subject_id']}_heatmap.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"探索热力图已保存: {output_file}")
        plt.close()

    def plot_rt_distribution(self):
        """绘制反应时分布"""
        rts = [t['reaction_time'] for t in self.trials if t['reaction_time'] is not None]

        if not rts:
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # 直方图
        ax1.hist(rts, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
        ax1.axvline(np.mean(rts), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(rts):.0f} ms')
        ax1.axvline(np.median(rts), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(rts):.0f} ms')
        ax1.set_xlabel('Reaction Time (ms)', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('RT Distribution', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 箱线图（正确vs错误）
        correct_rts = [t['reaction_time'] for t in self.trials
                      if t['reaction_time'] is not None and t['is_correct']]
        incorrect_rts = [t['reaction_time'] for t in self.trials
                        if t['reaction_time'] is not None and not t['is_correct']]

        data_to_plot = []
        labels = []
        if correct_rts:
            data_to_plot.append(correct_rts)
            labels.append('Correct')
        if incorrect_rts:
            data_to_plot.append(incorrect_rts)
            labels.append('Incorrect')

        if data_to_plot:
            bp = ax2.boxplot(data_to_plot, labels=labels, patch_artist=True)
            for patch, color in zip(bp['boxes'], ['lightgreen', 'lightcoral']):
                patch.set_facecolor(color)

            ax2.set_ylabel('Reaction Time (ms)', fontsize=12)
            ax2.set_title('RT by Accuracy', fontsize=14)
            ax2.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        output_file = f"analysis_{self.data['subject_id']}_rt.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"反应时分布图已保存: {output_file}")
        plt.close()


def main():
    """主函数"""
    if len(sys.argv) < 2:
        print("用法: python analyze_experiment_data.py <数据文件路径>")
        print("\n示例: python analyze_experiment_data.py data/sub01_20250101_120000.json")
        return

    data_file = sys.argv[1]

    if not os.path.exists(data_file):
        print(f"错误: 文件不存在 - {data_file}")
        return

    try:
        analyzer = ExperimentDataAnalyzer(data_file)
        analyzer.analyze_all()
    except Exception as e:
        print(f"分析过程中发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
