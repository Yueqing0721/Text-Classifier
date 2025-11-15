# 实验文件总览

## 📁 文件结构

```
Text-Classifier/
├── path_value_experiment.py      # 主实验脚本
├── test_experiment.py             # 测试版本（窗口模式）
├── analyze_experiment_data.py    # 数据分析脚本
├── visualize_stimulus.py         # 刺激可视化工具
│
├── requirements.txt               # Python依赖库列表
├── README_EXPERIMENT.md           # 详细实验说明文档
├── QUICKSTART.md                  # 快速入门指南
├── FILES_OVERVIEW.md              # 本文件
│
├── data/                          # 正式实验数据目录（自动创建）
├── test_data/                     # 测试数据目录（自动创建）
│
└── mvb_v250331_emk_reorganize.m  # 原始MonkeyLogic脚本（参考）
```

---

## 📄 文件详细说明

### 1. `path_value_experiment.py` ⭐
**主实验脚本（正式版）**

- **用途**: 运行正式实验
- **特点**:
  - 全屏模式
  - 探索时间10秒
  - 默认20个正式试次 + 3个练习试次
  - 数据保存在 `data/` 目录

- **运行方式**:
  ```bash
  python path_value_experiment.py
  ```

- **主要类**:
  - `ExperimentConfig`: 配置参数
  - `Node`: 节点数据结构
  - `Connection`: 连接数据结构
  - `StimulusGenerator`: 刺激生成器
  - `ShapeDrawer`: 图形绘制工具
  - `PathValueExperiment`: 实验主类

---

### 2. `test_experiment.py` 🧪
**测试版本脚本**

- **用途**: 快速测试实验流程
- **特点**:
  - 窗口模式（1280×720）
  - 探索时间5秒
  - 只有3个正式试次 + 1个练习试次
  - 数据保存在 `test_data/` 目录
  - 适合调试和演示

- **运行方式**:
  ```bash
  python test_experiment.py
  ```

- **何时使用**:
  - ✅ 第一次运行实验前测试
  - ✅ 向被试展示实验流程
  - ✅ 调试刺激呈现
  - ✅ 检查数据保存

---

### 3. `analyze_experiment_data.py` 📊
**数据分析脚本**

- **用途**: 分析单个被试的实验数据
- **功能**:
  - 计算正确率、反应时统计
  - 分析探索策略
  - 分析决策模式
  - 生成可视化图表:
    - 学习曲线
    - 节点探索热力图
    - 反应时分布图

- **运行方式**:
  ```bash
  python analyze_experiment_data.py data/sub01_20250101_120000.json
  ```

- **输出**:
  - 控制台文本报告
  - PNG图表文件（自动保存在当前目录）

- **依赖**:
  - numpy
  - matplotlib

---

### 4. `visualize_stimulus.py` 🎨
**刺激可视化工具**

- **用途**: 静态展示实验刺激（不运行实验）
- **功能**:
  - 查看刺激设计
  - 检查节点和连接布局
  - 测试不同显示模式
  - 保存刺激截图

- **运行方式**:
  ```bash
  python visualize_stimulus.py
  ```

- **交互控制**:
  - `1` - 显示所有内容
  - `2` - 显示遮罩
  - `3` - 部分揭示模式（点击交互）
  - `R` - 重新生成刺激
  - `S` - 保存截图
  - `ESC` - 退出

- **何时使用**:
  - ✅ 调整节点/连接位置
  - ✅ 检查颜色方案
  - ✅ 准备实验材料
  - ✅ 制作实验说明图

---

### 5. `requirements.txt` 📦
**Python依赖库列表**

- **内容**:
  ```
  pygame>=2.5.0         # 必需（实验运行）
  numpy>=1.24.0         # 数据分析
  matplotlib>=3.7.0     # 数据可视化
  pandas>=2.0.0         # 可选（高级分析）
  scipy>=1.10.0         # 可选（统计检验）
  seaborn>=0.12.0       # 可选（美化图表）
  ```

- **安装方式**:
  ```bash
  # 最小安装（只运行实验）
  pip install pygame

  # 完整安装（包含分析功能）
  pip install -r requirements.txt
  ```

---

### 6. `README_EXPERIMENT.md` 📖
**详细实验说明文档**

- **内容**:
  - 实验设计详解
  - 刺激结构说明
  - 实验流程描述
  - 参数配置指南
  - 数据格式说明
  - 故障排除
  - 自定义修改指南

- **适合对象**:
  - 实验设计者
  - 需要修改实验的研究者
  - 需要深入了解技术细节的用户

---

### 7. `QUICKSTART.md` 🚀
**快速入门指南**

- **内容**:
  - 5分钟快速开始
  - 操作说明
  - 常见问题解答
  - 实验检查清单
  - 给被试的简要说明

- **适合对象**:
  - 第一次使用的用户
  - 需要快速上手的研究助理
  - 需要运行实验但不修改代码的用户

---

### 8. `FILES_OVERVIEW.md` 📋
**本文件 - 文件总览**

- **内容**: 所有文件的用途和使用说明

---

### 9. `mvb_v250331_emk_reorganize.m` 🔬
**原始MonkeyLogic脚本**

- **用途**: 参考原始眼动实验设计
- **语言**: MATLAB (MonkeyLogic)
- **说明**: 本项目基于此脚本改编为人类鼠标点击实验

---

## 🗂️ 数据目录

### `data/` 目录
- **自动创建**: 首次运行正式实验时
- **内容**: 正式实验数据（JSON格式）
- **文件命名**: `[被试ID]_[时间戳].json`
- **示例**: `sub01_20250115_143022.json`

### `test_data/` 目录
- **自动创建**: 首次运行测试版本时
- **内容**: 测试数据（JSON格式）
- **用途**: 调试和演示，不用于正式分析

---

## 🔄 典型工作流程

### 首次使用
```bash
# 1. 安装依赖
pip install pygame

# 2. 运行测试版本
python test_experiment.py

# 3. 如果正常，运行正式实验
python path_value_experiment.py
```

### 数据收集后
```bash
# 分析单个被试数据
python analyze_experiment_data.py data/sub01_*.json

# 查看生成的图表
# analysis_sub01_learning.png
# analysis_sub01_heatmap.png
# analysis_sub01_rt.png
```

### 调试刺激
```bash
# 可视化刺激检查
python visualize_stimulus.py

# 按 R 多次生成不同刺激
# 按 S 保存截图
```

---

## ⚙️ 修改配置

### 场景1: 想改变试次数量
**编辑**: `path_value_experiment.py`
```python
class ExperimentConfig:
    NUM_TRIALS = 30           # 改成你想要的数量
    PRACTICE_TRIALS = 5
```

### 场景2: 想改变探索时间
**编辑**: `path_value_experiment.py`
```python
class ExperimentConfig:
    EXPLORATION_TIME = 15000  # 15秒
```

### 场景3: 想改变屏幕分辨率
**编辑**: `path_value_experiment.py`
```python
class ExperimentConfig:
    SCREEN_WIDTH = 1600
    SCREEN_HEIGHT = 900
```

### 场景4: 想改变节点价值范围
**编辑**: `path_value_experiment.py`
```python
class ExperimentConfig:
    MIN_VALUE = 1
    MAX_VALUE = 10  # 价值范围1-10
```

---

## 📊 数据分析扩展

### 使用Python进行批量分析
```python
import json
import glob

# 加载所有被试数据
data_files = glob.glob("data/*.json")
all_data = []

for file in data_files:
    with open(file, 'r') as f:
        all_data.append(json.load(f))

# 计算组平均正确率
accuracy_list = []
for subject_data in all_data:
    trials = subject_data['trials']
    correct = sum(1 for t in trials if t['is_correct'])
    accuracy = correct / len(trials)
    accuracy_list.append(accuracy)

print(f"组平均正确率: {sum(accuracy_list)/len(accuracy_list):.2%}")
```

---

## 🆘 快速问题解决

| 问题 | 解决方案 | 相关文件 |
|------|---------|---------|
| 不知道如何开始 | 查看QUICKSTART.md | `QUICKSTART.md` |
| 想了解实验设计细节 | 查看README_EXPERIMENT.md | `README_EXPERIMENT.md` |
| 全屏模式有问题 | 使用测试版本 | `test_experiment.py` |
| 想调整刺激外观 | 使用可视化工具 | `visualize_stimulus.py` |
| 不知道如何分析数据 | 使用分析脚本 | `analyze_experiment_data.py` |
| 想修改参数 | 编辑ExperimentConfig类 | `path_value_experiment.py` |

---

## 📞 技术支持检查清单

遇到问题时，请检查：
- [ ] Python版本 >= 3.7
- [ ] pygame已安装且版本 >= 2.5.0
- [ ] 屏幕分辨率设置正确
- [ ] 有写入权限（data/目录）
- [ ] 查看控制台错误信息
- [ ] 尝试运行test_experiment.py

---

**最后更新**: 2025-01-15
