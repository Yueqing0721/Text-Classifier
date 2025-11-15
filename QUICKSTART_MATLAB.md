# MATLAB版本 - 5分钟快速开始

## ⚡ 最快上手流程

### 1️⃣ 检查MATLAB版本
```matlab
version
% 需要 R2018b 或更高
```

### 2️⃣ 安装Psychtoolbox
```matlab
% 简化安装（自动检测系统）
cd ~/Documents/MATLAB  % macOS/Linux
% 或
cd('C:\toolbox')       % Windows

% 下载安装脚本
urlwrite('https://raw.github.com/Psychtoolbox-3/Psychtoolbox-3/master/Psychtoolbox/DownloadPsychtoolbox.m', 'DownloadPsychtoolbox.m');

% 运行安装
DownloadPsychtoolbox
```

⚠️ **安装时间**: 10-30分钟（取决于网速）

验证安装：
```matlab
PsychtoolboxVersion
% 应显示版本信息，如 "3.0.19"
```

### 3️⃣ 运行测试
```matlab
% 在实验文件所在目录运行
PathValueExperiment_Test
```

**测试版特点**：
- ✅ 窗口模式（非全屏）
- ✅ 探索5秒（正式10秒）
- ✅ 选择3秒（正式1秒）
- ✅ 只有1个练习 + 2个正式试次

### 4️⃣ 运行正式实验
```matlab
PathValueExperiment
% 输入被试编号，按空格开始
```

---

## 🎮 实验操作速查

| 阶段 | 操作 | 说明 |
|------|------|------|
| **探索** | 鼠标左键点击 | 揭示遮罩下的内容 |
| **选择** | 点击数字1-4 | 选择路径 |
| **继续** | 空格键 | 跳过指导语 |
| **退出** | ESC × 2 | 紧急退出 |

---

## 📊 快速分析数据

```matlab
% 找到最新的数据文件
files = dir('data_matlab/*.mat');
[~, idx] = max([files.datenum]);
latestFile = fullfile('data_matlab', files(idx).name);

% 分析
AnalyzeExperimentData(latestFile)
```

---

## ⚠️ 常见问题速查

### Psychtoolbox找不到？
```matlab
% 添加路径
addpath(genpath('C:\toolbox\Psychtoolbox'));  % Windows
addpath(genpath('~/Documents/MATLAB/Psychtoolbox'));  % macOS
savepath
```

### 全屏黑屏？
```matlab
% 使用窗口模式
% 编辑 PathValueExperiment.m 第74行：
[window, windowRect] = Screen('OpenWindow', 0, [0,0,0], [100,100,1400,900]);
```

### 卡在某个界面？
```matlab
% 命令窗口运行：
ShowCursor;
sca;  % Screen('CloseAll')
```

### 鼠标消失了？
```matlab
ShowCursor;
```

---

## 📝 快速修改参数

### 只想运行5个试次？
编辑 `PathValueExperiment.m` 第56行：
```matlab
config.numFormalTrials = 5;  % 改成5
```

### 探索时间改15秒？
编辑第26行：
```matlab
config.explorationTime = 15000;  % 15秒
```

### 选择时间改2秒？
编辑第27行：
```matlab
config.responseTime = 2000;  % 2秒
```

---

## 🎯 实验核心逻辑

```
注视点(1.5秒)
    ↓
探索阶段(10秒)
    - 点击黄/绿方块
    - 揭示形状+分数
    - 揭示连接/断连
    ↓
选择阶段(1秒)
    - 快速点击1-4
    ↓
反馈(仅练习)
    ↓
下一试次
```

---

## 💡 形状-分数对照表

| 形状 | 分数 | 备注 |
|------|------|------|
| ★ 星形 | 1 | 最低 |
| △ 三角 | 2 | |
| ● 圆形 | 3 | |
| ■ 方形 | 4 | |
| ◆ 菱形 | 5 | |
| ⬠ 五边形 | 6 | 最高 |

**固定映射！** 星形永远是1分，五边形永远是6分。

---

## 🚨 紧急情况处理

### 实验崩溃
```matlab
% 1. 按 Ctrl+C
% 2. 运行：
ShowCursor;
sca;
clear all;
```

### 数据丢失？
```matlab
% 检查自动保存
ls data_matlab/
% 或
dir('data_matlab')
```

### 屏幕卡死
```matlab
% 强制关闭所有Screen窗口
Screen('CloseAll');
```

---

## ✅ 实验前检查（30秒）

```matlab
% 快速测试脚本
fprintf('检查MATLAB版本...\n');
v = version;
fprintf('  %s\n', v);

fprintf('检查Psychtoolbox...\n');
try
    PsychtoolboxVersion
    fprintf('  ✓ Psychtoolbox已安装\n');
catch
    fprintf('  ✗ Psychtoolbox未找到！\n');
    return;
end

fprintf('测试Screen函数...\n');
try
    Screen('Preference', 'SkipSyncTests', 1);
    w = Screen('OpenWindow', 0, [0,0,0], [100,100,400,300]);
    Screen('Flip', w);
    WaitSecs(0.5);
    Screen('CloseAll');
    fprintf('  ✓ Screen测试通过\n');
catch ME
    fprintf('  ✗ Screen测试失败: %s\n', ME.message);
    Screen('CloseAll');
end

fprintf('\n一切就绪！可以运行实验。\n');
```

---

## 📖 详细文档

- 完整说明: `README_MATLAB.md`
- 参数配置: 见README第"参数配置"章节
- 数据分析: `AnalyzeExperimentData.m`

---

**祝实验顺利！** 🎉
