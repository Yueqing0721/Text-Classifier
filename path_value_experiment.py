"""
Path Value Decision Experiment
基于多阶段价值决策的人类行为实验
被试通过点击遮罩探索路径，选择最高价值路径
"""

import pygame
import random
import time
import json
import os
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict, Optional
import math

# ============================================================================
# 实验参数配置
# ============================================================================

class ExperimentConfig:
    """实验配置参数"""

    # 屏幕设置
    SCREEN_WIDTH = 1920
    SCREEN_HEIGHT = 1080
    FPS = 60

    # 时间参数（毫秒）
    FIXATION_TIME = 1500
    EXPLORATION_TIME = 10000
    RESPONSE_TIME = 5000
    FEEDBACK_TIME = 2000
    ITI = 1000  # Inter-trial interval

    # 空间布局参数
    NODE_RADIUS = 25
    MASK_SIZE = 60  # 遮罩方块大小
    LINE_WIDTH = 4
    HORIZONTAL_SPACING = 180  # 水平间距
    VERTICAL_SPACING = 120    # 垂直间距

    # 颜色定义 (R, G, B)
    COLOR_BLACK = (0, 0, 0)
    COLOR_WHITE = (255, 255, 255)
    COLOR_GRAY = (128, 128, 128)
    COLOR_YELLOW = (255, 220, 0)
    COLOR_GREEN = (50, 200, 50)
    COLOR_RED = (200, 50, 50)
    COLOR_BLUE = (50, 50, 200)
    COLOR_PURPLE = (150, 50, 200)
    COLOR_ORANGE = (255, 140, 0)

    # 价值范围
    MIN_VALUE = 1
    MAX_VALUE = 6

    # 实验设置
    NUM_TRIALS = 20  # 试次数量
    PRACTICE_TRIALS = 3  # 练习试次


# ============================================================================
# 数据结构定义
# ============================================================================

@dataclass
class Node:
    """节点数据结构"""
    id: int
    layer: int  # 第几层（0-6）
    position: Tuple[int, int]
    shape_type: int  # 0-5 对应不同形状
    value: int  # 1-6
    path_indices: List[int]  # 属于哪些路径 (0-3表示路径1-4)


@dataclass
class Connection:
    """连接线数据结构"""
    from_node: int
    to_node: int
    is_broken: bool  # 是否断连
    path_indices: List[int]


@dataclass
class MouseEvent:
    """鼠标事件记录"""
    timestamp: float
    x: int
    y: int
    event_type: str  # 'move', 'click', 'reveal'
    target: Optional[str] = None  # 点击的目标（node_id, connection_id等）


@dataclass
class TrialData:
    """单个试次数据"""
    trial_number: int
    start_time: float
    nodes: List[Dict]
    connections: List[Dict]
    broken_paths: List[int]
    path_values: List[int]
    optimal_path: int
    mouse_trajectory: List[Dict]
    reveals: List[Dict]  # 揭示顺序
    response: Optional[int]
    reaction_time: Optional[float]
    is_correct: bool
    exploration_time: float


# ============================================================================
# 图形绘制类
# ============================================================================

class ShapeDrawer:
    """图形绘制工具"""

    @staticmethod
    def draw_star(surface, center, radius, color, border_color, border_width=2):
        """绘制五角星"""
        points = []
        for i in range(10):
            angle = math.pi / 2 + (2 * math.pi * i / 10)
            r = radius if i % 2 == 0 else radius * 0.4
            x = center[0] + r * math.cos(angle)
            y = center[1] - r * math.sin(angle)
            points.append((x, y))
        pygame.draw.polygon(surface, color, points)
        pygame.draw.polygon(surface, border_color, points, border_width)

    @staticmethod
    def draw_triangle(surface, center, radius, color, border_color, border_width=2):
        """绘制三角形"""
        points = []
        for i in range(3):
            angle = math.pi / 2 + (2 * math.pi * i / 3)
            x = center[0] + radius * math.cos(angle)
            y = center[1] - radius * math.sin(angle)
            points.append((x, y))
        pygame.draw.polygon(surface, color, points)
        pygame.draw.polygon(surface, border_color, points, border_width)

    @staticmethod
    def draw_circle(surface, center, radius, color, border_color, border_width=2):
        """绘制圆形"""
        pygame.draw.circle(surface, color, center, radius)
        pygame.draw.circle(surface, border_color, center, radius, border_width)

    @staticmethod
    def draw_square(surface, center, radius, color, border_color, border_width=2):
        """绘制正方形"""
        rect = pygame.Rect(0, 0, radius * 2, radius * 2)
        rect.center = center
        pygame.draw.rect(surface, color, rect)
        pygame.draw.rect(surface, border_color, rect, border_width)

    @staticmethod
    def draw_diamond(surface, center, radius, color, border_color, border_width=2):
        """绘制菱形"""
        points = [
            (center[0], center[1] - radius),
            (center[0] + radius, center[1]),
            (center[0], center[1] + radius),
            (center[0] - radius, center[1])
        ]
        pygame.draw.polygon(surface, color, points)
        pygame.draw.polygon(surface, border_color, points, border_width)

    @staticmethod
    def draw_pentagon(surface, center, radius, color, border_color, border_width=2):
        """绘制五边形"""
        points = []
        for i in range(5):
            angle = math.pi / 2 + (2 * math.pi * i / 5)
            x = center[0] + radius * math.cos(angle)
            y = center[1] - radius * math.sin(angle)
            points.append((x, y))
        pygame.draw.polygon(surface, color, points)
        pygame.draw.polygon(surface, border_color, points, border_width)

    @classmethod
    def draw_shape(cls, surface, shape_type, center, radius, color, border_color, border_width=2):
        """根据类型绘制形状"""
        draw_functions = [
            cls.draw_star,
            cls.draw_triangle,
            cls.draw_circle,
            cls.draw_square,
            cls.draw_diamond,
            cls.draw_pentagon
        ]
        draw_functions[shape_type](surface, center, radius, color, border_color, border_width)


# ============================================================================
# 刺激生成器
# ============================================================================

class StimulusGenerator:
    """刺激生成器 - 生成节点、连接和价值"""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.screen_center = (config.SCREEN_WIDTH // 2, config.SCREEN_HEIGHT // 2)

    def generate_trial_stimulus(self) -> Tuple[List[Node], List[Connection], Dict]:
        """
        生成一个试次的所有刺激
        返回: (节点列表, 连接列表, 元数据)
        """
        nodes = self._create_node_structure()
        connections = self._create_connections()
        broken_paths = self._assign_broken_connections(connections)
        self._assign_values_and_shapes(nodes, broken_paths)

        # 计算路径价值
        path_values = self._calculate_path_values(nodes, connections)

        metadata = {
            'broken_paths': broken_paths,
            'path_values': path_values,
            'optimal_path': path_values.index(max(path_values))
        }

        return nodes, connections, metadata

    def _create_node_structure(self) -> List[Node]:
        """创建节点结构（18个节点）"""
        nodes = []

        # 定义每层的节点配置 [节点ID列表, 垂直位置列表, 路径归属]
        # Layer 0: 节点1
        # Layer 1: 节点2, 3
        # Layer 2: 节点4, 5, 6, 7
        # Layer 3: 节点8, 9, 10, 11
        # Layer 4: 节点12, 13, 14, 15
        # Layer 5: 节点16, 17
        # Layer 6: 节点18

        layer_config = [
            # (layer, node_ids, vertical_positions, path_memberships)
            (0, [1], [0], [[0, 1, 2, 3]]),
            (1, [2, 3], [-1.5, 1.5], [[0, 1], [2, 3]]),
            (2, [4, 5, 6, 7], [-3, -1, 1, 3], [[0], [1], [2], [3]]),
            (3, [8, 9, 10, 11], [-3, -1, 1, 3], [[0], [1], [2], [3]]),
            (4, [12, 13, 14, 15], [-3, -1, 1, 3], [[0], [1], [2], [3]]),
            (5, [16, 17], [-1.5, 1.5], [[0, 1], [2, 3]]),
            (6, [18], [0], [[0, 1, 2, 3]])
        ]

        # 计算起始X位置（左侧留白）
        start_x = self.screen_center[0] - (6 * self.config.HORIZONTAL_SPACING) // 2

        for layer, node_ids, v_positions, path_memberships in layer_config:
            x = start_x + layer * self.config.HORIZONTAL_SPACING

            for node_id, v_pos, paths in zip(node_ids, v_positions, path_memberships):
                y = self.screen_center[1] + int(v_pos * self.config.VERTICAL_SPACING)

                node = Node(
                    id=node_id,
                    layer=layer,
                    position=(x, y),
                    shape_type=0,  # 稍后分配
                    value=0,       # 稍后分配
                    path_indices=paths
                )
                nodes.append(node)

        return nodes

    def _create_connections(self) -> List[Connection]:
        """创建连接结构"""
        # 定义所有连接 (from_id, to_id, path_indices)
        connection_defs = [
            # Layer 0 -> 1
            (1, 2, [0, 1]),
            (1, 3, [2, 3]),
            # Layer 1 -> 2
            (2, 4, [0]),
            (2, 5, [1]),
            (3, 6, [2]),
            (3, 7, [3]),
            # Layer 2 -> 3
            (4, 8, [0]),
            (5, 9, [1]),
            (6, 10, [2]),
            (7, 11, [3]),
            # Layer 3 -> 4
            (8, 12, [0]),
            (9, 13, [1]),
            (10, 14, [2]),
            (11, 15, [3]),
            # Layer 4 -> 5
            (12, 16, [0]),
            (13, 16, [1]),
            (14, 17, [2]),
            (15, 17, [3]),
            # Layer 5 -> 6
            (16, 18, [0, 1]),
            (17, 18, [2, 3])
        ]

        connections = []
        for from_id, to_id, paths in connection_defs:
            conn = Connection(
                from_node=from_id,
                to_node=to_id,
                is_broken=False,  # 稍后分配
                path_indices=paths
            )
            connections.append(conn)

        return connections

    def _assign_broken_connections(self, connections: List[Connection]) -> List[int]:
        """
        分配断连的连接
        规则：4条路径中任意2条断连，但不能在首尾连接处断连
        返回：断连的路径索引列表
        """
        # 随机选择2条路径断连
        broken_paths = random.sample([0, 1, 2, 3], 2)

        # 不能断连的连接：1->2, 1->3, 16->18, 17->18
        forbidden_connections = [(1, 2), (1, 3), (16, 18), (17, 18)]

        for path_idx in broken_paths:
            # 找到属于该路径且可断连的连接
            available_conns = [
                conn for conn in connections
                if path_idx in conn.path_indices
                and (conn.from_node, conn.to_node) not in forbidden_connections
                and len(conn.path_indices) == 1  # 只选择独属于该路径的连接
            ]

            if available_conns:
                # 随机选择一个连接断开
                chosen_conn = random.choice(available_conns)
                chosen_conn.is_broken = True

        return broken_paths

    def _assign_values_and_shapes(self, nodes: List[Node], broken_paths: List[int]):
        """
        分配节点的形状和价值
        确保两条未断连路径的总价值不同
        """
        # 为所有节点随机分配形状
        for node in nodes:
            node.shape_type = random.randint(0, 5)

        # 迭代直到找到合适的价值分配
        max_iterations = 100
        for _ in range(max_iterations):
            # 随机分配价值
            for node in nodes:
                node.value = random.randint(self.config.MIN_VALUE, self.config.MAX_VALUE)

            # 检查未断连路径的价值是否不同
            intact_paths = [i for i in range(4) if i not in broken_paths]

            if len(intact_paths) == 2:
                # 计算两条完整路径的价值
                path_values = self._calculate_path_values_simple(nodes)
                value1 = path_values[intact_paths[0]]
                value2 = path_values[intact_paths[1]]

                if value1 != value2:
                    return  # 找到合适的分配

        # 如果100次都没找到，强制修改最后一个节点的值
        path_values = self._calculate_path_values_simple(nodes)
        intact_paths = [i for i in range(4) if i not in broken_paths]
        if len(intact_paths) == 2 and path_values[intact_paths[0]] == path_values[intact_paths[1]]:
            # 修改最后一个节点的值
            nodes[-1].value = (nodes[-1].value % self.config.MAX_VALUE) + 1

    def _calculate_path_values_simple(self, nodes: List[Node]) -> List[int]:
        """简单计算4条路径的价值（仅基于节点价值）"""
        path_definitions = [
            [1, 2, 4, 8, 12, 16, 18],   # 路径0
            [1, 2, 5, 9, 13, 16, 18],   # 路径1
            [1, 3, 6, 10, 14, 17, 18],  # 路径2
            [1, 3, 7, 11, 15, 17, 18]   # 路径3
        ]

        node_dict = {node.id: node for node in nodes}
        path_values = []

        for path_def in path_definitions:
            total = sum(node_dict[node_id].value for node_id in path_def)
            path_values.append(total)

        return path_values

    def _calculate_path_values(self, nodes: List[Node], connections: List[Connection]) -> List[int]:
        """
        计算4条路径的实际价值（考虑断连）
        断连的路径价值为0
        """
        path_values = self._calculate_path_values_simple(nodes)

        # 检查每条路径是否有断连
        for i in range(4):
            path_conns = [conn for conn in connections if i in conn.path_indices]
            if any(conn.is_broken for conn in path_conns):
                path_values[i] = 0  # 断连路径价值为0

        return path_values


# ============================================================================
# 实验主类
# ============================================================================

class PathValueExperiment:
    """路径价值决策实验主类"""

    def __init__(self, subject_id: str, is_practice: bool = False):
        self.subject_id = subject_id
        self.is_practice = is_practice
        self.config = ExperimentConfig()

        # 初始化Pygame
        pygame.init()
        self.screen = pygame.display.set_mode(
            (self.config.SCREEN_WIDTH, self.config.SCREEN_HEIGHT),
            pygame.FULLSCREEN
        )
        pygame.display.set_caption("Path Value Experiment")
        self.clock = pygame.time.Clock()
        self.font_large = pygame.font.Font(None, 72)
        self.font_medium = pygame.font.Font(None, 48)
        self.font_small = pygame.font.Font(None, 36)

        # 刺激生成器
        self.stimulus_gen = StimulusGenerator(self.config)

        # 数据存储
        self.all_trial_data = []
        self.current_trial_data = None

        # 创建数据目录
        self.data_dir = "data"
        os.makedirs(self.data_dir, exist_ok=True)

    def run(self):
        """运行实验"""
        self._show_instructions()

        # 练习试次
        if not self.is_practice:
            print("开始练习试次...")
            for trial_num in range(1, self.config.PRACTICE_TRIALS + 1):
                self._run_trial(trial_num, is_practice=True)
            self._show_message("练习结束！\n\n准备开始正式实验\n\n按空格键继续", wait_for_space=True)

        # 正式试次
        print("开始正式试次...")
        for trial_num in range(1, self.config.NUM_TRIALS + 1):
            self._run_trial(trial_num, is_practice=False)

            # 每5个试次休息一次
            if trial_num % 5 == 0 and trial_num < self.config.NUM_TRIALS:
                self._show_message(f"已完成 {trial_num}/{self.config.NUM_TRIALS} 个试次\n\n休息一下\n\n按空格键继续", wait_for_space=True)

        # 实验结束
        self._show_message("实验结束！\n\n感谢您的参与！", duration=3000)
        self._save_data()
        pygame.quit()

    def _show_instructions(self):
        """显示指导语"""
        instructions = [
            "欢迎参加本实验！",
            "",
            "实验说明：",
            "1. 屏幕上会出现一个路径网络",
            "2. 所有节点和连接都被方块遮盖",
            "3. 请用鼠标点击方块来揭示内容",
            "4. 探索时间为10秒",
            "5. 时间到后，请选择您认为价值最高的路径（1-4）",
            "6. 注意：有些路径可能是断开的！",
            "",
            "按空格键开始实验"
        ]

        self.screen.fill(self.config.COLOR_BLACK)
        y_offset = 200
        for line in instructions:
            text_surf = self.font_small.render(line, True, self.config.COLOR_WHITE)
            text_rect = text_surf.get_rect(center=(self.config.SCREEN_WIDTH // 2, y_offset))
            self.screen.blit(text_surf, text_rect)
            y_offset += 50

        pygame.display.flip()

        waiting = True
        while waiting:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    exit()
                if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    waiting = False

    def _run_trial(self, trial_number: int, is_practice: bool):
        """运行单个试次"""
        print(f"Trial {trial_number} 开始")

        # 生成刺激
        nodes, connections, metadata = self.stimulus_gen.generate_trial_stimulus()

        # 初始化试次数据
        self.current_trial_data = TrialData(
            trial_number=trial_number,
            start_time=time.time(),
            nodes=[asdict(n) for n in nodes],
            connections=[asdict(c) for c in connections],
            broken_paths=metadata['broken_paths'],
            path_values=metadata['path_values'],
            optimal_path=metadata['optimal_path'],
            mouse_trajectory=[],
            reveals=[],
            response=None,
            reaction_time=None,
            is_correct=False,
            exploration_time=0
        )

        # 1. 注视点
        self._show_fixation()

        # 2. 探索阶段
        revealed_nodes, revealed_connections = self._exploration_phase(nodes, connections)

        # 3. 选择阶段
        response, rt = self._response_phase()

        # 保存数据
        self.current_trial_data.response = response
        self.current_trial_data.reaction_time = rt
        self.current_trial_data.is_correct = (response == metadata['optimal_path'])

        if not is_practice:
            self.all_trial_data.append(asdict(self.current_trial_data))

        # 4. 反馈（可选）
        if is_practice:
            self._show_feedback(metadata)

        # 5. ITI
        pygame.time.wait(self.config.ITI)

    def _show_fixation(self):
        """显示注视点"""
        self.screen.fill(self.config.COLOR_BLACK)
        center = (self.config.SCREEN_WIDTH // 2, self.config.SCREEN_HEIGHT // 2)
        pygame.draw.circle(self.screen, self.config.COLOR_WHITE, center, 10)
        pygame.display.flip()
        pygame.time.wait(self.config.FIXATION_TIME)

    def _exploration_phase(self, nodes: List[Node], connections: List[Connection]) -> Tuple[set, set]:
        """
        探索阶段 - 被试点击揭示遮罩
        返回：(已揭示的节点ID集合, 已揭示的连接索引集合)
        """
        revealed_nodes = set()
        revealed_connections = set()

        start_time = pygame.time.get_ticks()
        exploring = True

        # 创建节点和连接的遮罩矩形
        node_rects = {}
        for node in nodes:
            rect = pygame.Rect(0, 0, self.config.MASK_SIZE, self.config.MASK_SIZE)
            rect.center = node.position
            node_rects[node.id] = rect

        conn_rects = {}
        node_dict = {n.id: n for n in nodes}
        for idx, conn in enumerate(connections):
            from_pos = node_dict[conn.from_node].position
            to_pos = node_dict[conn.to_node].position

            # 计算连接中点作为遮罩位置
            mid_x = (from_pos[0] + to_pos[0]) // 2
            mid_y = (from_pos[1] + to_pos[1]) // 2

            rect = pygame.Rect(0, 0, self.config.MASK_SIZE, self.config.MASK_SIZE)
            rect.center = (mid_x, mid_y)
            conn_rects[idx] = rect

        while exploring:
            current_time = pygame.time.get_ticks()
            elapsed = current_time - start_time
            remaining = max(0, self.config.EXPLORATION_TIME - elapsed)

            # 检查是否超时
            if remaining == 0:
                exploring = False
                self.current_trial_data.exploration_time = elapsed
                break

            # 处理事件
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    exit()

                if event.type == pygame.MOUSEMOTION:
                    # 记录鼠标轨迹
                    self.current_trial_data.mouse_trajectory.append({
                        'timestamp': time.time(),
                        'x': event.pos[0],
                        'y': event.pos[1],
                        'event_type': 'move'
                    })

                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    mouse_pos = event.pos

                    # 检查是否点击节点遮罩
                    for node_id, rect in node_rects.items():
                        if rect.collidepoint(mouse_pos) and node_id not in revealed_nodes:
                            revealed_nodes.add(node_id)
                            self.current_trial_data.reveals.append({
                                'timestamp': time.time(),
                                'type': 'node',
                                'id': node_id
                            })
                            self.current_trial_data.mouse_trajectory.append({
                                'timestamp': time.time(),
                                'x': mouse_pos[0],
                                'y': mouse_pos[1],
                                'event_type': 'reveal_node',
                                'target': node_id
                            })
                            break

                    # 检查是否点击连接遮罩
                    for conn_idx, rect in conn_rects.items():
                        if rect.collidepoint(mouse_pos) and conn_idx not in revealed_connections:
                            revealed_connections.add(conn_idx)
                            self.current_trial_data.reveals.append({
                                'timestamp': time.time(),
                                'type': 'connection',
                                'id': conn_idx
                            })
                            self.current_trial_data.mouse_trajectory.append({
                                'timestamp': time.time(),
                                'x': mouse_pos[0],
                                'y': mouse_pos[1],
                                'event_type': 'reveal_connection',
                                'target': conn_idx
                            })
                            break

            # 绘制场景
            self._draw_exploration_scene(nodes, connections, revealed_nodes, revealed_connections,
                                        node_rects, conn_rects, remaining)

            self.clock.tick(self.config.FPS)

        return revealed_nodes, revealed_connections

    def _draw_exploration_scene(self, nodes, connections, revealed_nodes, revealed_connections,
                               node_rects, conn_rects, remaining_time):
        """绘制探索场景"""
        self.screen.fill(self.config.COLOR_BLACK)

        node_dict = {n.id: n for n in nodes}

        # 1. 绘制已揭示的连接线
        for idx, conn in enumerate(connections):
            if idx in revealed_connections:
                from_pos = node_dict[conn.from_node].position
                to_pos = node_dict[conn.to_node].position

                if conn.is_broken:
                    # 断连：绘制两段短线
                    mid_x = (from_pos[0] + to_pos[0]) // 2
                    mid_y = (from_pos[1] + to_pos[1]) // 2
                    gap = 20

                    # 计算方向向量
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
                else:
                    # 正常连接
                    pygame.draw.line(self.screen, self.config.COLOR_WHITE, from_pos, to_pos,
                                   self.config.LINE_WIDTH)

        # 2. 绘制已揭示的节点
        for node in nodes:
            if node.id in revealed_nodes:
                # 根据价值选择颜色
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
                value_text = self.font_small.render(str(node.value), True, self.config.COLOR_WHITE)
                text_rect = value_text.get_rect(center=node.position)
                self.screen.blit(value_text, text_rect)

        # 3. 绘制未揭示的节点遮罩
        for node_id, rect in node_rects.items():
            if node_id not in revealed_nodes:
                mask_color = self.config.COLOR_YELLOW if node_id % 2 == 0 else self.config.COLOR_GREEN
                pygame.draw.rect(self.screen, mask_color, rect)
                pygame.draw.rect(self.screen, self.config.COLOR_BLACK, rect, 2)

        # 4. 绘制未揭示的连接遮罩
        for conn_idx, rect in conn_rects.items():
            if conn_idx not in revealed_connections:
                mask_color = self.config.COLOR_GREEN if conn_idx % 2 == 0 else self.config.COLOR_YELLOW
                pygame.draw.rect(self.screen, mask_color, rect)
                pygame.draw.rect(self.screen, self.config.COLOR_BLACK, rect, 2)

        # 5. 绘制倒计时
        seconds_left = remaining_time // 1000
        ms_left = (remaining_time % 1000) // 100
        timer_text = self.font_medium.render(f"剩余时间: {seconds_left}.{ms_left}s", True, self.config.COLOR_WHITE)
        self.screen.blit(timer_text, (50, 50))

        pygame.display.flip()

    def _response_phase(self) -> Tuple[Optional[int], Optional[float]]:
        """
        选择阶段 - 被试选择路径
        返回：(选择的路径索引, 反应时)
        """
        self.screen.fill(self.config.COLOR_BLACK)

        # 绘制提示
        prompt = self.font_large.render("请选择价值最高的路径", True, self.config.COLOR_WHITE)
        prompt_rect = prompt.get_rect(center=(self.config.SCREEN_WIDTH // 2, 200))
        self.screen.blit(prompt, prompt_rect)

        # 绘制选项按钮
        button_rects = {}
        button_y = self.config.SCREEN_HEIGHT // 2
        button_spacing = 200
        start_x = self.config.SCREEN_WIDTH // 2 - (3 * button_spacing) // 2

        for i in range(4):
            x = start_x + i * button_spacing
            rect = pygame.Rect(0, 0, 150, 150)
            rect.center = (x, button_y)
            button_rects[i] = rect

        start_time = pygame.time.get_ticks()
        response = None
        rt = None

        waiting = True
        while waiting:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    exit()

                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    mouse_pos = event.pos
                    for path_idx, rect in button_rects.items():
                        if rect.collidepoint(mouse_pos):
                            response = path_idx
                            rt = pygame.time.get_ticks() - start_time
                            waiting = False
                            break

            # 绘制按钮
            self.screen.fill(self.config.COLOR_BLACK)
            self.screen.blit(prompt, prompt_rect)

            mouse_pos = pygame.mouse.get_pos()
            for path_idx, rect in button_rects.items():
                # 鼠标悬停效果
                if rect.collidepoint(mouse_pos):
                    color = self.config.COLOR_YELLOW
                else:
                    color = self.config.COLOR_WHITE

                pygame.draw.rect(self.screen, color, rect, 5)

                # 绘制路径编号
                label = self.font_large.render(str(path_idx + 1), True, color)
                label_rect = label.get_rect(center=rect.center)
                self.screen.blit(label, label_rect)

            pygame.display.flip()
            self.clock.tick(self.config.FPS)

        return response, rt

    def _show_feedback(self, metadata):
        """显示反馈（仅练习试次）"""
        optimal = metadata['optimal_path']
        values = metadata['path_values']
        broken = metadata['broken_paths']

        response = self.current_trial_data.response
        is_correct = (response == optimal)

        self.screen.fill(self.config.COLOR_BLACK)

        y_offset = 200

        # 结果反馈
        if is_correct:
            result_text = self.font_large.render("正确！", True, self.config.COLOR_GREEN)
        else:
            result_text = self.font_large.render("错误！", True, self.config.COLOR_RED)

        result_rect = result_text.get_rect(center=(self.config.SCREEN_WIDTH // 2, y_offset))
        self.screen.blit(result_text, result_rect)
        y_offset += 100

        # 路径信息
        info_lines = [
            f"您选择了路径 {response + 1}",
            f"最优路径是 {optimal + 1}",
            "",
            "各路径价值："
        ]

        for i, (value, path_num) in enumerate(zip(values, [1, 2, 3, 4])):
            status = " (断开)" if i in broken else ""
            info_lines.append(f"  路径{path_num}: {value}{status}")

        for line in info_lines:
            text = self.font_small.render(line, True, self.config.COLOR_WHITE)
            text_rect = text.get_rect(center=(self.config.SCREEN_WIDTH // 2, y_offset))
            self.screen.blit(text, text_rect)
            y_offset += 50

        pygame.display.flip()
        pygame.time.wait(self.config.FEEDBACK_TIME)

    def _show_message(self, message: str, duration: int = None, wait_for_space: bool = False):
        """显示消息"""
        self.screen.fill(self.config.COLOR_BLACK)

        lines = message.split('\n')
        y_offset = self.config.SCREEN_HEIGHT // 2 - (len(lines) * 40) // 2

        for line in lines:
            text = self.font_medium.render(line, True, self.config.COLOR_WHITE)
            text_rect = text.get_rect(center=(self.config.SCREEN_WIDTH // 2, y_offset))
            self.screen.blit(text, text_rect)
            y_offset += 60

        pygame.display.flip()

        if wait_for_space:
            waiting = True
            while waiting:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        exit()
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                        waiting = False
        elif duration:
            pygame.time.wait(duration)

    def _save_data(self):
        """保存实验数据"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.data_dir}/{self.subject_id}_{timestamp}.json"

        data = {
            'subject_id': self.subject_id,
            'timestamp': timestamp,
            'config': {
                'exploration_time': self.config.EXPLORATION_TIME,
                'num_trials': self.config.NUM_TRIALS,
            },
            'trials': self.all_trial_data
        }

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"数据已保存至: {filename}")


# ============================================================================
# 主程序入口
# ============================================================================

def main():
    """主程序"""
    print("=" * 60)
    print("路径价值决策实验")
    print("=" * 60)

    # 获取被试信息
    subject_id = input("请输入被试编号: ").strip()
    if not subject_id:
        subject_id = f"test_{int(time.time())}"

    # 创建并运行实验
    experiment = PathValueExperiment(subject_id)
    experiment.run()


if __name__ == "__main__":
    main()
