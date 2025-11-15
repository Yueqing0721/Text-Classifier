"""
实验测试脚本（窗口模式，缩短时间参数）
用于快速测试实验流程
"""

import sys
import os

# 导入主实验模块
from path_value_experiment import (
    PathValueExperiment, ExperimentConfig, pygame
)


class TestConfig(ExperimentConfig):
    """测试配置 - 缩短时间参数"""

    # 窗口模式（非全屏）
    SCREEN_WIDTH = 1280
    SCREEN_HEIGHT = 720

    # 缩短时间参数
    FIXATION_TIME = 500
    EXPLORATION_TIME = 5000  # 5秒探索
    RESPONSE_TIME = 5000
    FEEDBACK_TIME = 2000
    ITI = 500

    # 减少试次
    NUM_TRIALS = 3
    PRACTICE_TRIALS = 1


class TestExperiment(PathValueExperiment):
    """测试实验类"""

    def __init__(self, subject_id: str):
        self.subject_id = subject_id
        self.is_practice = False
        self.config = TestConfig()  # 使用测试配置

        # 初始化Pygame（窗口模式）
        pygame.init()
        self.screen = pygame.display.set_mode(
            (self.config.SCREEN_WIDTH, self.config.SCREEN_HEIGHT),
            # 移除 pygame.FULLSCREEN，使用窗口模式
        )
        pygame.display.set_caption("Path Value Experiment - TEST MODE")
        self.clock = pygame.time.Clock()
        self.font_large = pygame.font.Font(None, 72)
        self.font_medium = pygame.font.Font(None, 48)
        self.font_small = pygame.font.Font(None, 36)

        # 导入刺激生成器
        from path_value_experiment import StimulusGenerator
        self.stimulus_gen = StimulusGenerator(self.config)

        # 数据存储
        self.all_trial_data = []
        self.current_trial_data = None

        # 创建测试数据目录
        self.data_dir = "test_data"
        os.makedirs(self.data_dir, exist_ok=True)

    def _show_instructions(self):
        """显示测试模式指导语"""
        instructions = [
            "【测试模式】",
            "",
            "实验说明：",
            "1. 点击黄色/绿色方块揭示内容",
            "2. 探索时间: 5秒（正式实验为10秒）",
            "3. 红色断线表示路径不通",
            "4. 选择价值最高的完整路径",
            "",
            "本次测试: 1个练习 + 3个正式试次",
            "",
            "按空格键开始"
        ]

        self.screen.fill(self.config.COLOR_BLACK)
        y_offset = 150
        for line in instructions:
            if line.startswith("【"):
                text_surf = self.font_medium.render(line, True, self.config.COLOR_YELLOW)
            else:
                text_surf = self.font_small.render(line, True, self.config.COLOR_WHITE)
            text_rect = text_surf.get_rect(center=(self.config.SCREEN_WIDTH // 2, y_offset))
            self.screen.blit(text_surf, text_rect)
            y_offset += 45

        pygame.display.flip()

        waiting = True
        while waiting:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    exit()
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        waiting = False
                    elif event.key == pygame.K_ESCAPE:
                        pygame.quit()
                        exit()


def main():
    """主函数"""
    print("=" * 60)
    print("路径价值决策实验 - 测试模式")
    print("=" * 60)
    print("\n注意:")
    print("- 窗口模式运行")
    print("- 时间参数缩短（探索5秒）")
    print("- 只有4个试次（1练习+3正式）")
    print("- 数据保存在 test_data/ 目录")
    print("- 按 ESC 可随时退出\n")

    # 获取被试信息
    subject_id = input("请输入被试编号（直接回车使用'test'）: ").strip()
    if not subject_id:
        subject_id = "test"

    # 创建并运行测试
    experiment = TestExperiment(subject_id)
    experiment.run()

    print("\n测试完成！")
    print(f"数据文件保存在: test_data/ 目录")


if __name__ == "__main__":
    main()
