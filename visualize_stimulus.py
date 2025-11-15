"""
刺激可视化脚本
静态展示实验刺激的样子（不运行实验）
用于检查刺激设计和调试
"""

import pygame
import sys
from path_value_experiment import (
    ExperimentConfig, StimulusGenerator, ShapeDrawer
)


class StimulusVisualizer:
    """刺激可视化工具"""

    def __init__(self):
        self.config = ExperimentConfig()
        self.config.SCREEN_WIDTH = 1400
        self.config.SCREEN_HEIGHT = 900

        pygame.init()
        self.screen = pygame.display.set_mode(
            (self.config.SCREEN_WIDTH, self.config.SCREEN_HEIGHT)
        )
        pygame.display.set_caption("Stimulus Visualizer")
        self.clock = pygame.time.Clock()
        self.font_small = pygame.font.Font(None, 24)
        self.font_medium = pygame.font.Font(None, 32)

        self.generator = StimulusGenerator(self.config)

        # 生成一个示例刺激
        self.nodes, self.connections, self.metadata = self.generator.generate_trial_stimulus()
        self.node_dict = {n.id: n for n in self.nodes}

        self.show_mode = 'all'  # 'all', 'masked', 'partial'
        self.revealed_items = set()

    def run(self):
        """运行可视化"""
        print("=" * 60)
        print("刺激可视化工具")
        print("=" * 60)
        print("\n控制说明:")
        print("  1 - 显示所有内容")
        print("  2 - 显示遮罩")
        print("  3 - 部分揭示模式（点击揭示）")
        print("  R - 重新生成刺激")
        print("  S - 保存截图")
        print("  ESC - 退出")
        print()

        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_1:
                        self.show_mode = 'all'
                        print("模式: 显示全部")
                    elif event.key == pygame.K_2:
                        self.show_mode = 'masked'
                        print("模式: 显示遮罩")
                    elif event.key == pygame.K_3:
                        self.show_mode = 'partial'
                        self.revealed_items.clear()
                        print("模式: 部分揭示（点击揭示）")
                    elif event.key == pygame.K_r:
                        self._regenerate_stimulus()
                    elif event.key == pygame.K_s:
                        self._save_screenshot()

                if event.type == pygame.MOUSEBUTTONDOWN and self.show_mode == 'partial':
                    self._handle_click(event.pos)

            self._draw()
            self.clock.tick(60)

        pygame.quit()

    def _regenerate_stimulus(self):
        """重新生成刺激"""
        self.nodes, self.connections, self.metadata = self.generator.generate_trial_stimulus()
        self.node_dict = {n.id: n for n in self.nodes}
        self.revealed_items.clear()
        print("\n已重新生成刺激")
        self._print_stimulus_info()

    def _print_stimulus_info(self):
        """打印刺激信息"""
        print(f"  断连路径: {[p+1 for p in self.metadata['broken_paths']]}")
        print(f"  路径价值: {self.metadata['path_values']}")
        print(f"  最优路径: {self.metadata['optimal_path']+1}")

    def _handle_click(self, pos):
        """处理点击事件"""
        # 检查节点
        for node in self.nodes:
            dist = ((pos[0] - node.position[0])**2 + (pos[1] - node.position[1])**2)**0.5
            if dist < self.config.MASK_SIZE / 2:
                if f"node_{node.id}" in self.revealed_items:
                    self.revealed_items.remove(f"node_{node.id}")
                else:
                    self.revealed_items.add(f"node_{node.id}")
                return

        # 检查连接
        for idx, conn in enumerate(self.connections):
            from_pos = self.node_dict[conn.from_node].position
            to_pos = self.node_dict[conn.to_node].position
            mid_x = (from_pos[0] + to_pos[0]) // 2
            mid_y = (from_pos[1] + to_pos[1]) // 2

            dist = ((pos[0] - mid_x)**2 + (pos[1] - mid_y)**2)**0.5
            if dist < self.config.MASK_SIZE / 2:
                if f"conn_{idx}" in self.revealed_items:
                    self.revealed_items.remove(f"conn_{idx}")
                else:
                    self.revealed_items.add(f"conn_{idx}")
                return

    def _draw(self):
        """绘制场景"""
        self.screen.fill(self.config.COLOR_BLACK)

        if self.show_mode == 'all':
            self._draw_all_revealed()
        elif self.show_mode == 'masked':
            self._draw_all_masked()
        elif self.show_mode == 'partial':
            self._draw_partial()

        self._draw_info_panel()
        pygame.display.flip()

    def _draw_all_revealed(self):
        """绘制全部揭示状态"""
        # 绘制连接线
        for conn in self.connections:
            from_pos = self.node_dict[conn.from_node].position
            to_pos = self.node_dict[conn.to_node].position

            if conn.is_broken:
                self._draw_broken_line(from_pos, to_pos)
            else:
                pygame.draw.line(self.screen, self.config.COLOR_WHITE,
                               from_pos, to_pos, self.config.LINE_WIDTH)

        # 绘制节点
        for node in self.nodes:
            self._draw_node(node)

    def _draw_all_masked(self):
        """绘制全部遮罩状态"""
        # 绘制连接遮罩
        for idx, conn in enumerate(self.connections):
            from_pos = self.node_dict[conn.from_node].position
            to_pos = self.node_dict[conn.to_node].position
            mid_x = (from_pos[0] + to_pos[0]) // 2
            mid_y = (from_pos[1] + to_pos[1]) // 2

            self._draw_mask((mid_x, mid_y), idx % 2)

        # 绘制节点遮罩
        for node in self.nodes:
            self._draw_mask(node.position, node.id % 2)

    def _draw_partial(self):
        """绘制部分揭示状态"""
        # 绘制连接
        for idx, conn in enumerate(self.connections):
            from_pos = self.node_dict[conn.from_node].position
            to_pos = self.node_dict[conn.to_node].position
            mid_x = (from_pos[0] + to_pos[0]) // 2
            mid_y = (from_pos[1] + to_pos[1]) // 2

            if f"conn_{idx}" in self.revealed_items:
                if conn.is_broken:
                    self._draw_broken_line(from_pos, to_pos)
                else:
                    pygame.draw.line(self.screen, self.config.COLOR_WHITE,
                                   from_pos, to_pos, self.config.LINE_WIDTH)
            else:
                self._draw_mask((mid_x, mid_y), idx % 2)

        # 绘制节点
        for node in self.nodes:
            if f"node_{node.id}" in self.revealed_items:
                self._draw_node(node)
            else:
                self._draw_mask(node.position, node.id % 2)

    def _draw_node(self, node):
        """绘制节点"""
        # 颜色映射
        value_colors = [
            self.config.COLOR_GRAY,
            self.config.COLOR_BLUE,
            self.config.COLOR_GREEN,
            self.config.COLOR_YELLOW,
            self.config.COLOR_ORANGE,
            self.config.COLOR_RED,
            self.config.COLOR_PURPLE
        ]
        color = value_colors[node.value]

        ShapeDrawer.draw_shape(
            self.screen,
            node.shape_type,
            node.position,
            self.config.NODE_RADIUS,
            color,
            self.config.COLOR_WHITE,
            border_width=3
        )

        # 绘制价值数字
        value_text = self.font_medium.render(str(node.value), True, self.config.COLOR_WHITE)
        text_rect = value_text.get_rect(center=node.position)
        self.screen.blit(value_text, text_rect)

        # 绘制节点ID（小字）
        id_text = self.font_small.render(f"#{node.id}", True, self.config.COLOR_GRAY)
        id_rect = id_text.get_rect(center=(node.position[0], node.position[1] + 40))
        self.screen.blit(id_text, id_rect)

    def _draw_mask(self, position, color_type):
        """绘制遮罩"""
        rect = pygame.Rect(0, 0, self.config.MASK_SIZE, self.config.MASK_SIZE)
        rect.center = position

        mask_color = self.config.COLOR_YELLOW if color_type == 0 else self.config.COLOR_GREEN
        pygame.draw.rect(self.screen, mask_color, rect)
        pygame.draw.rect(self.screen, self.config.COLOR_BLACK, rect, 2)

    def _draw_broken_line(self, from_pos, to_pos):
        """绘制断连的线"""
        import math

        mid_x = (from_pos[0] + to_pos[0]) // 2
        mid_y = (from_pos[1] + to_pos[1]) // 2
        gap = 20

        # 计算方向
        dx = to_pos[0] - from_pos[0]
        dy = to_pos[1] - from_pos[1]
        length = math.sqrt(dx**2 + dy**2)
        dx, dy = dx/length, dy/length

        # 第一段
        end1_x = mid_x - gap * dx
        end1_y = mid_y - gap * dy
        pygame.draw.line(self.screen, self.config.COLOR_RED, from_pos,
                       (int(end1_x), int(end1_y)), self.config.LINE_WIDTH)

        # 第二段
        start2_x = mid_x + gap * dx
        start2_y = mid_y + gap * dy
        pygame.draw.line(self.screen, self.config.COLOR_RED,
                       (int(start2_x), int(start2_y)), to_pos, self.config.LINE_WIDTH)

    def _draw_info_panel(self):
        """绘制信息面板"""
        panel_x = 20
        panel_y = 20

        info_lines = [
            f"模式: {self.show_mode.upper()}",
            "",
            "路径信息:",
        ]

        # 路径价值信息
        path_values = self.metadata['path_values']
        broken_paths = self.metadata['broken_paths']
        optimal_path = self.metadata['optimal_path']

        for i in range(4):
            status = ""
            if i in broken_paths:
                status = " [断连]"
            elif i == optimal_path:
                status = " [最优]"

            info_lines.append(f"  路径{i+1}: {path_values[i]:2d}分{status}")

        info_lines.extend([
            "",
            "控制:",
            "  1-全部 2-遮罩 3-部分",
            "  R-重生成 S-截图",
        ])

        # 绘制半透明背景
        panel_width = 250
        panel_height = len(info_lines) * 25 + 20
        panel_surface = pygame.Surface((panel_width, panel_height))
        panel_surface.set_alpha(200)
        panel_surface.fill((30, 30, 30))
        self.screen.blit(panel_surface, (panel_x, panel_y))

        # 绘制文本
        y = panel_y + 10
        for line in info_lines:
            if "[最优]" in line:
                color = self.config.COLOR_GREEN
            elif "[断连]" in line:
                color = self.config.COLOR_RED
            else:
                color = self.config.COLOR_WHITE

            text = self.font_small.render(line, True, color)
            self.screen.blit(text, (panel_x + 10, y))
            y += 25

    def _save_screenshot(self):
        """保存截图"""
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"stimulus_screenshot_{timestamp}.png"
        pygame.image.save(self.screen, filename)
        print(f"截图已保存: {filename}")


def main():
    """主函数"""
    visualizer = StimulusVisualizer()
    visualizer.run()


if __name__ == "__main__":
    main()
