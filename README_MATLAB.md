# 路径价值决策实验 - MATLAB版本

## 📖 实验简介

基于MonkeyLogic MVB任务改编的人类行为实验，使用MATLAB + Psychtoolbox实现。被试通过鼠标点击遮罩探索路径网络，选择价值最高的完整路径。

## 🎯 实验设计

### 刺激结构
- **18个节点**，7层树状结构
- **4条完整路径**（从节点1到节点18）
- **随机2条路径断连**
- **6种形状对应固定分值**：
  - ★ 星形 = 1分
  - △ 三角形 = 2分
  - ● 圆形 = 3分
  - ■ 方形 = 4分
  - ◆ 菱形 = 5分
  - ⬠ 五边形 = 6分

### 路径结构
```
      1 → 2 → 4 → 8  → 12 → 16 → 18  (路径1)
          ↓   5 → 9  → 13 ↗
          3 → 6 → 10 → 14 → 17 ↗     (路径3)
              7 → 11 → 15 ↗           (路径4)
```

### 实验流程
1. **注视点** (1500ms) - 白色圆点
2. **探索阶段** (10000ms) - 点击遮罩揭示内容
3. **选择阶段** (1000ms) - 选择路径1-4
4. **反馈** (仅练习，2000ms) - 显示正确答案和分数

## 💻 系统要求

### 必需软件
- MATLAB R2018b 或更高版本
- **Psychtoolbox-3**（必需！）
  - 官网: http://psychtoolbox.org/
  - 安装指南: http://psychtoolbox.org/download/

### 推荐配置
- 操作系统: Windows 10/11, macOS, Linux
- 屏幕: 1920×1080 或更高分辨率
- 内存: 8GB+

## 🚀 快速开始

### 步骤1: 安装Psychtoolbox

#### Windows
```matlab
% 在MATLAB命令窗口运行：
cd('C:\toolbox')  % 选择安装目录
urlwrite('https://raw.github.com/Psychtoolbox-3/Psychtoolbox-3/master/Psychtoolbox/DownloadPsychtoolbox.m', 'DownloadPsychtoolbox.m');
DownloadPsychtoolbox('C:\toolbox')
```

#### macOS/Linux
```matlab
% 在MATLAB命令窗口运行：
cd ~/Documents/MATLAB
urlwrite('https://raw.github.com/Psychtoolbox-3/Psychtoolbox-3/master/Psychtoolbox/DownloadPsychtoolbox.m', 'DownloadPsychtoolbox.m');
DownloadPsychtoolbox
```

验证安装：
```matlab
PsychtoolboxVersion
```

### 步骤2: 运行测试版本

```matlab
% 窗口模式，时间缩短，快速测试
PathValueExperiment_Test
```

### 步骤3: 运行正式实验

```matlab
% 全屏模式，完整时间参数
PathValueExperiment
```

## 📁 文件说明

### 核心文件

| 文件名 | 说明 | 用途 |
|--------|------|------|
| `PathValueExperiment.m` | 主实验脚本 | 正式实验（全屏，20试次）|
| `PathValueExperiment_Test.m` | 测试版本 | 快速测试（窗口，2试次）|
| `AnalyzeExperimentData.m` | 数据分析 | 分析.mat数据文件 |
| `README_MATLAB.md` | 本文档 | 使用说明 |

### 数据目录
- `data_matlab/` - 正式实验数据
- `test_data_matlab/` - 测试数据

## 🎮 实验操作

### 被试操作
- **鼠标左键** - 点击遮罩揭示内容
- **鼠标左键** - 选择路径（1-4）
- **空格键** - 继续（指导语界面）

### 主试操作
- **ESC** - 紧急退出（按两次）
- **Ctrl+C** - MATLAB命令窗口中止

## ⚙️ 参数配置

### 修改时间参数
编辑 `PathValueExperiment.m` 第24-29行：

```matlab
% 时间参数 (毫秒)
config.fixationTime = 1500;        % 注视时间
config.explorationTime = 10000;    % 探索时间（10秒）
config.responseTime = 1000;        % 选择时间（1秒）
config.feedbackTime = 2000;        % 反馈时间
config.ITI = 1000;                 % 试次间隔
```

### 修改试次数量
编辑第55-56行：

```matlab
config.numPracticeTrials = 3;      % 练习试次
config.numFormalTrials = 20;       % 正式试次
```

### 修改空间布局
编辑第32-36行：

```matlab
config.nodeRadius = 35;            % 节点半径
config.maskSize = 80;              % 遮罩大小
config.lineWidth = 4;              % 线宽
config.horizontalSpacing = 150;    % 水平间距
config.verticalSpacing = 100;      % 垂直间距
```

### 使用窗口模式（非全屏）
编辑第74行，修改为：

```matlab
% 全屏模式（原始）
[window, windowRect] = Screen('OpenWindow', screenNumber, config.colors.black);

% 改为窗口模式
[window, windowRect] = Screen('OpenWindow', screenNumber, config.colors.black, [100, 100, 1400, 900]);
```

## 📊 数据分析

### 分析单个被试
```matlab
% 方式1：直接指定文件
AnalyzeExperimentData('data_matlab/sub01_20250115_143022.mat')

% 方式2：使用通配符
files = dir('data_matlab/sub01_*.mat');
AnalyzeExperimentData(fullfile('data_matlab', files(1).name))
```

### 输出内容
- **文本报告**（命令窗口）：
  - 正确率统计
  - 反应时分析
  - 探索策略分析

- **图表文件**（PNG格式）：
  - `analysis_[ID]_learning.png` - 学习曲线
  - `analysis_[ID]_heatmap.png` - 节点探索热力图
  - `analysis_[ID]_rt.png` - 反应时分布

### 批量分析
```matlab
% 加载所有被试数据
files = dir('data_matlab/*.mat');

allAccuracy = [];
allRT = [];

for i = 1:length(files)
    load(fullfile('data_matlab', files(i).name));

    % 计算正确率
    correct = 0;
    total = length(data.trials);
    for j = 1:total
        if data.trials{j}.isCorrect
            correct = correct + 1;
        end
    end
    accuracy = correct / total;
    allAccuracy = [allAccuracy, accuracy];

    fprintf('%s: %.2f%%\n', data.subjectID, accuracy * 100);
end

fprintf('\n组平均正确率: %.2f%%\n', mean(allAccuracy) * 100);
```

## 📦 数据结构

### MAT文件内容
```matlab
data =
  struct with fields:
    subjectID: 'sub01'
    timestamp: '20250115_143022'
    config: [1×1 struct]       % 实验配置
    trials: {20×1 cell}        % 试次数据
```

### 单个试次数据
```matlab
trial =
  struct with fields:
    trialNumber: 1
    isPractice: 0
    nodes: [18×1 struct]          % 节点信息
    connections: [20×1 struct]    % 连接信息
    brokenPaths: [2, 4]           % 断连的路径
    pathValues: [15, 0, 18, 0]    % 各路径价值
    optimalPath: 3                % 最优路径
    mouseTrajectory: [n×1 struct] % 鼠标轨迹
    reveals: [m×1 struct]         % 揭示顺序
    response: 3                   % 被试选择
    reactionTime: 856             % 反应时(ms)
    isCorrect: 1                  % 是否正确
```

## 🔧 常见问题

### Q1: Psychtoolbox安装失败？
**A**:
1. 确保MATLAB版本 >= R2018b
2. 使用管理员权限运行MATLAB
3. 查看官方安装指南: http://psychtoolbox.org/download/
4. macOS可能需要安装Xcode Command Line Tools

### Q2: Screen函数报错？
**A**:
```matlab
% 跳过同步测试（仅调试用）
Screen('Preference', 'SkipSyncTests', 1);

% 如仍有问题，检查显卡驱动
```

### Q3: 全屏模式黑屏？
**A**:
- 使用窗口模式测试（见上文"使用窗口模式"）
- 检查是否有多显示器冲突
- 尝试修改 `screenNumber = max(screens);` 为 `screenNumber = 0;`

### Q4: 鼠标不响应？
**A**:
```matlab
% 确保鼠标未被隐藏，在调试时可注释掉：
% HideCursor(window);

% 如需退出，按Ctrl+C，然后运行：
ShowCursor;
sca;
```

### Q5: 中文显示乱码？
**A**:
```matlab
% 修改字体设置
Screen('TextFont', window, 'Microsoft YaHei');  % Windows
Screen('TextFont', window, 'PingFang SC');      % macOS
```

### Q6: 探索时间太短/太长？
**A**:
```matlab
% 修改config.explorationTime（毫秒）
config.explorationTime = 15000;  % 改为15秒
```

## 📝 实验检查清单

运行正式实验前：
- [ ] Psychtoolbox已安装并测试
- [ ] 测试版本运行正常
- [ ] 屏幕分辨率适配
- [ ] 鼠标灵敏度适中
- [ ] 环境安静无干扰
- [ ] 被试已理解任务
- [ ] 数据保存目录有写权限
- [ ] 关闭其他MATLAB脚本

## 🎓 给被试的说明

```
欢迎参加实验！

你的任务：
1. 屏幕会显示一个路径网络（从左到右）
2. 所有节点和连接都被彩色方块遮盖
3. 你有10秒时间点击方块揭示内容：
   - 节点显示形状和分数
   - 连接线显示是否断开（红色缺口=断开）
4. 探索结束后，你有1秒时间选择路径1-4
5. 目标：选择总分最高的完整路径

形状-分数对应（固定）：
★ 星形 = 1分
△ 三角 = 2分
● 圆形 = 3分
■ 方形 = 4分
◆ 菱形 = 5分
⬠ 五边形 = 6分

注意：断开的路径不能选择（总分=0）

准备好了吗？按空格键开始！
```

## 🔬 与原始MonkeyLogic脚本的对应

| 原脚本功能 | MATLAB版实现 | 说明 |
|-----------|-------------|------|
| eye_ tracker | GetMouse() | 鼠标代替眼动 |
| eventmarker() | 时间戳记录 | 记录事件时间 |
| SingleTarget() | 鼠标点击检测 | 区域检测 |
| MultiTarget() | 多区域点击 | 揭示机制 |
| goodmonkey() | 视觉反馈 | 练习反馈 |
| CircleGraphic | drawCircle() | 形状绘制 |
| PolygonGraphic | drawStar()等 | 形状绘制 |

## 📧 技术支持

遇到问题：
1. 查看Psychtoolbox文档: `help Psychtoolbox`
2. 检查MATLAB版本: `version`
3. 测试屏幕: `Screen('Version')`
4. 检查错误堆栈: `dbstack`

## 📄 许可证

MIT License

---

**实验设计**: 基于 mvb_v250331_emk_reorganize.m
**实现**: MATLAB + Psychtoolbox-3
**最后更新**: 2025-01-15
