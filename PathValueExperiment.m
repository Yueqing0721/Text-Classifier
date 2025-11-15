% PathValueExperiment.m
% 基于多阶段价值决策的人类行为实验（MATLAB版本）
% 被试通过鼠标点击遮罩探索路径，选择最高价值路径
%
% 需要: Psychtoolbox (http://psychtoolbox.org/)
% 运行: PathValueExperiment
%
% 作者: Based on MVB task (mvb_v250331_emk_reorganize.m)
% 日期: 2025-01-15

function PathValueExperiment()
    % 清空工作区
    clear all;
    close all;
    sca; % Screen('CloseAll')

    try
        %% ==================== 实验参数设置 ====================
        config = struct();

        % 被试信息
        config.subjectID = input('请输入被试编号: ', 's');
        if isempty(config.subjectID)
            config.subjectID = sprintf('test_%d', round(now*86400));
        end

        % 时间参数 (毫秒)
        config.fixationTime = 1500;
        config.explorationTime = 10000;
        config.responseTime = 1000;  % 选择时间只有1秒！
        config.feedbackTime = 2000;
        config.ITI = 1000;

        % 空间参数
        config.nodeRadius = 35;
        config.maskSize = 80;
        config.lineWidth = 4;
        config.horizontalSpacing = 150;
        config.verticalSpacing = 100;

        % 颜色定义 [R G B] (0-255)
        config.colors.black = [0, 0, 0];
        config.colors.white = [255, 255, 255];
        config.colors.gray = [128, 128, 128];
        config.colors.yellow = [255, 220, 0];
        config.colors.green = [50, 200, 50];
        config.colors.red = [200, 50, 50];
        config.colors.blue = [50, 100, 200];

        % 形状-价值映射 (固定)
        % 1=星形, 2=三角, 3=圆形, 4=方形, 5=菱形, 6=五边形
        config.shapeValueMap = [1, 2, 3, 4, 5, 6];

        % 试次设置
        config.numPracticeTrials = 3;
        config.numFormalTrials = 20;

        % 数据目录
        config.dataDir = 'data_matlab';
        if ~exist(config.dataDir, 'dir')
            mkdir(config.dataDir);
        end

        %% ==================== Psychtoolbox 初始化 ====================
        fprintf('\n初始化Psychtoolbox...\n');

        % 跳过同步测试（仅用于调试，正式实验请注释掉）
        Screen('Preference', 'SkipSyncTests', 1);

        % 获取屏幕编号
        screens = Screen('Screens');
        screenNumber = max(screens);

        % 打开窗口
        [window, windowRect] = Screen('OpenWindow', screenNumber, config.colors.black);

        % 获取屏幕中心
        [config.screenXpixels, config.screenYpixels] = Screen('WindowSize', window);
        [config.xCenter, config.yCenter] = RectCenter(windowRect);

        % 设置混合模式（用于抗锯齿）
        Screen('BlendFunction', window, 'GL_SRC_ALPHA', 'GL_ONE_MINUS_SRC_ALPHA');

        % 隐藏鼠标光标
        HideCursor(window);

        % 设置文字属性
        Screen('TextFont', window, 'Arial');
        Screen('TextSize', window, 30);

        % 获取刷新率
        config.ifi = Screen('GetFlipInterval', window);

        fprintf('屏幕分辨率: %d x %d\n', config.screenXpixels, config.screenYpixels);
        fprintf('刷新率: %.2f Hz\n', 1/config.ifi);

        %% ==================== 显示指导语 ====================
        showInstructions(window, config);

        %% ==================== 练习试次 ====================
        fprintf('\n开始练习试次...\n');
        for trialNum = 1:config.numPracticeTrials
            fprintf('练习试次 %d/%d\n', trialNum, config.numPracticeTrials);
            runTrial(window, config, trialNum, true);
        end

        % 练习结束提示
        DrawFormattedText(window, double('练习结束！\n\n准备开始正式实验\n\n按空格键继续'), ...
            'center', 'center', config.colors.white);
        Screen('Flip', window);
        waitForSpace();

        %% ==================== 正式试次 ====================
        fprintf('\n开始正式试次...\n');
        allTrialData = cell(config.numFormalTrials, 1);

        for trialNum = 1:config.numFormalTrials
            fprintf('正式试次 %d/%d\n', trialNum, config.numFormalTrials);
            trialData = runTrial(window, config, trialNum, false);
            allTrialData{trialNum} = trialData;

            % 每5个试次休息
            if mod(trialNum, 5) == 0 && trialNum < config.numFormalTrials
                restMsg = sprintf('已完成 %d/%d 个试次\n\n休息一下\n\n按空格键继续', ...
                    trialNum, config.numFormalTrials);
                DrawFormattedText(window, double(restMsg), 'center', 'center', config.colors.white);
                Screen('Flip', window);
                waitForSpace();
            end
        end

        %% ==================== 实验结束 ====================
        DrawFormattedText(window, double('实验结束！\n\n感谢您的参与！'), ...
            'center', 'center', config.colors.white);
        Screen('Flip', window);
        WaitSecs(3);

        % 保存数据
        saveData(config, allTrialData);

        % 清理
        ShowCursor();
        sca;

        fprintf('\n实验顺利完成！\n');

    catch ME
        % 错误处理
        ShowCursor();
        sca;
        rethrow(ME);
    end
end


%% ==================== 运行单个试次 ====================
function trialData = runTrial(window, config, trialNumber, isPractice)
    % 初始化试次数据
    trialData = struct();
    trialData.trialNumber = trialNumber;
    trialData.isPractice = isPractice;
    trialData.startTime = GetSecs();

    % 生成刺激
    [nodes, connections, metadata] = generateStimulus(config);
    trialData.nodes = nodes;
    trialData.connections = connections;
    trialData.brokenPaths = metadata.brokenPaths;
    trialData.pathValues = metadata.pathValues;
    trialData.optimalPath = metadata.optimalPath;

    % 初始化记录
    trialData.mouseTrajectory = [];
    trialData.reveals = [];
    trialData.response = [];
    trialData.reactionTime = [];
    trialData.isCorrect = false;

    %% 1. 注视点阶段
    showFixation(window, config);

    %% 2. 探索阶段
    [revealedNodes, revealedConns, mouseData, revealData] = ...
        explorationPhase(window, config, nodes, connections);

    trialData.mouseTrajectory = mouseData;
    trialData.reveals = revealData;
    trialData.revealedNodes = revealedNodes;
    trialData.revealedConns = revealedConns;

    %% 3. 选择阶段
    [response, rt] = responsePhase(window, config);

    trialData.response = response;
    trialData.reactionTime = rt;
    trialData.isCorrect = (response == metadata.optimalPath);

    %% 4. 反馈（仅练习）
    if isPractice
        showFeedback(window, config, trialData, metadata);
    end

    %% 5. ITI
    WaitSecs(config.ITI / 1000);
end


%% ==================== 生成刺激 ====================
function [nodes, connections, metadata] = generateStimulus(config)
    % 创建节点结构
    nodes = createNodes(config);

    % 创建连接结构
    connections = createConnections();

    % 分配断连
    brokenPaths = assignBrokenConnections(connections);

    % 分配形状和价值
    nodes = assignShapesAndValues(nodes, config, brokenPaths);

    % 计算路径价值
    pathValues = calculatePathValues(nodes, connections);

    % 找到最优路径
    validPaths = find(pathValues > 0);
    if ~isempty(validPaths)
        [~, maxIdx] = max(pathValues(validPaths));
        optimalPath = validPaths(maxIdx);
    else
        optimalPath = 1; % 默认
    end

    % 元数据
    metadata = struct();
    metadata.brokenPaths = brokenPaths;
    metadata.pathValues = pathValues;
    metadata.optimalPath = optimalPath;
end


%% ==================== 创建节点 ====================
function nodes = createNodes(config)
    % 节点结构：18个节点，7层
    % Layer 0: 节点1
    % Layer 1: 节点2-3
    % Layer 2: 节点4-7
    % Layer 3: 节点8-11
    % Layer 4: 节点12-15
    % Layer 5: 节点16-17
    % Layer 6: 节点18

    layerConfig = {
        % {layer, nodeIDs, vPositions, pathMemberships}
        {0, [1], [0], {[1,2,3,4]}};
        {1, [2,3], [-1.5, 1.5], {[1,2], [3,4]}};
        {2, [4,5,6,7], [-3,-1,1,3], {[1],[2],[3],[4]}};
        {3, [8,9,10,11], [-3,-1,1,3], {[1],[2],[3],[4]}};
        {4, [12,13,14,15], [-3,-1,1,3], {[1],[2],[3],[4]}};
        {5, [16,17], [-1.5,1.5], {[1,2],[3,4]}};
        {6, [18], [0], {[1,2,3,4]}};
    };

    % 计算起始X位置
    startX = config.xCenter - (6 * config.horizontalSpacing) / 2;

    nodes = [];
    nodeIdx = 1;

    for i = 1:length(layerConfig)
        layer = layerConfig{i}{1};
        nodeIDs = layerConfig{i}{2};
        vPositions = layerConfig{i}{3};
        pathMems = layerConfig{i}{4};

        x = startX + layer * config.horizontalSpacing;

        for j = 1:length(nodeIDs)
            node = struct();
            node.id = nodeIDs(j);
            node.layer = layer;
            node.x = x;
            node.y = config.yCenter + vPositions(j) * config.verticalSpacing;
            node.pathIndices = pathMems{j};
            node.shapeType = 0; % 稍后分配
            node.value = 0;     % 稍后分配

            nodes = [nodes; node];
            nodeIdx = nodeIdx + 1;
        end
    end
end


%% ==================== 创建连接 ====================
function connections = createConnections()
    % 定义所有连接 [from_id, to_id, path_indices]
    connDefs = [
        1, 2, [1,2];
        1, 3, [3,4];
        2, 4, [1];
        2, 5, [2];
        3, 6, [3];
        3, 7, [4];
        4, 8, [1];
        5, 9, [2];
        6, 10, [3];
        7, 11, [4];
        8, 12, [1];
        9, 13, [2];
        10, 14, [3];
        11, 15, [4];
        12, 16, [1];
        13, 16, [2];
        14, 17, [3];
        15, 17, [4];
        16, 18, [1,2];
        17, 18, [3,4];
    ];

    connections = [];
    for i = 1:size(connDefs, 1)
        conn = struct();
        conn.fromNode = connDefs(i, 1);
        conn.toNode = connDefs(i, 2);
        conn.pathIndices = connDefs(i, 3:end);
        conn.pathIndices(conn.pathIndices == 0) = [];
        conn.isBroken = false;
        connections = [connections; conn];
    end
end


%% ==================== 分配断连 ====================
function brokenPaths = assignBrokenConnections(connections)
    % 随机选择2条路径断连
    brokenPaths = randsample(4, 2);

    % 不能断连的连接：1->2, 1->3, 16->18, 17->18
    forbidden = [1,2; 1,3; 16,18; 17,18];

    for pathIdx = brokenPaths'
        % 找到属于该路径且可断连的连接
        available = [];
        for i = 1:length(connections)
            conn = connections(i);
            % 检查是否属于该路径
            if ismember(pathIdx, conn.pathIndices)
                % 检查是否只属于该路径
                if length(conn.pathIndices) == 1
                    % 检查是否在禁止列表中
                    isForbidden = false;
                    for j = 1:size(forbidden, 1)
                        if conn.fromNode == forbidden(j,1) && conn.toNode == forbidden(j,2)
                            isForbidden = true;
                            break;
                        end
                    end
                    if ~isForbidden
                        available = [available; i];
                    end
                end
            end
        end

        % 随机选择一个断开
        if ~isempty(available)
            chosen = available(randi(length(available)));
            connections(chosen).isBroken = true;
        end
    end
end


%% ==================== 分配形状和价值 ====================
function nodes = assignShapesAndValues(nodes, config, brokenPaths)
    % 形状随机分配到所有位置
    % 但要确保形状-价值映射固定：星=1, 三角=2, 圆=3, 方=4, 菱形=5, 五边形=6

    maxIterations = 100;
    for iter = 1:maxIterations
        % 随机分配形状
        for i = 1:length(nodes)
            nodes(i).shapeType = randi(6);
            nodes(i).value = config.shapeValueMap(nodes(i).shapeType);
        end

        % 检查两条完整路径价值是否不同
        intactPaths = setdiff(1:4, brokenPaths);

        if length(intactPaths) == 2
            pathValues = calculatePathValuesSimple(nodes);
            if pathValues(intactPaths(1)) ~= pathValues(intactPaths(2))
                return; % 找到合适的分配
            end
        else
            return; % 少于2条完整路径，直接返回
        end
    end

    % 如果100次都没找到，强制修改最后一个节点
    nodes(end).shapeType = mod(nodes(end).shapeType, 6) + 1;
    nodes(end).value = config.shapeValueMap(nodes(end).shapeType);
end


%% ==================== 计算路径价值（简单版）====================
function pathValues = calculatePathValuesSimple(nodes)
    % 4条路径的节点定义
    pathDefs = {
        [1,2,4,8,12,16,18];   % 路径1
        [1,2,5,9,13,16,18];   % 路径2
        [1,3,6,10,14,17,18];  % 路径3
        [1,3,7,11,15,17,18];  % 路径4
    };

    pathValues = zeros(1, 4);
    for i = 1:4
        total = 0;
        for nodeId = pathDefs{i}
            nodeIdx = find([nodes.id] == nodeId);
            if ~isempty(nodeIdx)
                total = total + nodes(nodeIdx).value;
            end
        end
        pathValues(i) = total;
    end
end


%% ==================== 计算路径价值（考虑断连）====================
function pathValues = calculatePathValues(nodes, connections)
    pathValues = calculatePathValuesSimple(nodes);

    % 检查断连
    for i = 1:4
        for j = 1:length(connections)
            if connections(j).isBroken && ismember(i, connections(j).pathIndices)
                pathValues(i) = 0;
                break;
            end
        end
    end
end


%% ==================== 显示注视点 ====================
function showFixation(window, config)
    % 绘制白色注视点
    Screen('FillOval', window, config.colors.white, ...
        [config.xCenter-10, config.yCenter-10, config.xCenter+10, config.yCenter+10]);
    Screen('Flip', window);
    WaitSecs(config.fixationTime / 1000);
end


%% ==================== 探索阶段 ====================
function [revealedNodes, revealedConns, mouseData, revealData] = ...
    explorationPhase(window, config, nodes, connections)

    revealedNodes = [];
    revealedConns = [];
    mouseData = [];
    revealData = [];

    startTime = GetSecs();

    % 预计算遮罩矩形
    nodeMasks = [];
    for i = 1:length(nodes)
        rect = [nodes(i).x - config.maskSize/2, ...
                nodes(i).y - config.maskSize/2, ...
                nodes(i).x + config.maskSize/2, ...
                nodes(i).y + config.maskSize/2];
        nodeMasks = [nodeMasks; rect];
    end

    connMasks = [];
    for i = 1:length(connections)
        fromIdx = find([nodes.id] == connections(i).fromNode);
        toIdx = find([nodes.id] == connections(i).toNode);
        midX = (nodes(fromIdx).x + nodes(toIdx).x) / 2;
        midY = (nodes(fromIdx).y + nodes(toIdx).y) / 2;

        rect = [midX - config.maskSize/2, ...
                midY - config.maskSize/2, ...
                midX + config.maskSize/2, ...
                midY + config.maskSize/2];
        connMasks = [connMasks; rect];
    end

    % 主循环
    while true
        elapsed = (GetSecs() - startTime) * 1000;
        remaining = max(0, config.explorationTime - elapsed);

        if remaining <= 0
            break;
        end

        % 获取鼠标位置和按键
        [mx, my, buttons] = GetMouse(window);

        % 记录鼠标轨迹
        mouseData = [mouseData; struct('time', GetSecs(), 'x', mx, 'y', my, 'clicked', buttons(1))];

        % 检测点击
        if buttons(1) % 左键点击
            WaitSecs(0.1); % 防抖

            % 检查是否点击节点
            for i = 1:length(nodes)
                if mx >= nodeMasks(i,1) && mx <= nodeMasks(i,3) && ...
                   my >= nodeMasks(i,2) && my <= nodeMasks(i,4)
                    if ~ismember(i, revealedNodes)
                        revealedNodes = [revealedNodes, i];
                        revealData = [revealData; struct('time', GetSecs(), 'type', 'node', 'id', i)];
                    end
                    break;
                end
            end

            % 检查是否点击连接
            for i = 1:length(connections)
                if mx >= connMasks(i,1) && mx <= connMasks(i,3) && ...
                   my >= connMasks(i,2) && my <= connMasks(i,4)
                    if ~ismember(i, revealedConns)
                        revealedConns = [revealedConns, i];
                        revealData = [revealData; struct('time', GetSecs(), 'type', 'connection', 'id', i)];
                    end
                    break;
                end
            end
        end

        % 绘制场景
        drawExplorationScene(window, config, nodes, connections, ...
            revealedNodes, revealedConns, nodeMasks, connMasks, remaining);

        Screen('Flip', window);
    end
end


%% ==================== 绘制探索场景 ====================
function drawExplorationScene(window, config, nodes, connections, ...
    revealedNodes, revealedConns, nodeMasks, connMasks, remaining)

    % 1. 绘制已揭示的连接
    for i = 1:length(connections)
        if ismember(i, revealedConns)
            fromIdx = find([nodes.id] == connections(i).fromNode);
            toIdx = find([nodes.id] == connections(i).toNode);

            if connections(i).isBroken
                drawBrokenLine(window, config, ...
                    nodes(fromIdx).x, nodes(fromIdx).y, ...
                    nodes(toIdx).x, nodes(toIdx).y);
            else
                Screen('DrawLine', window, config.colors.white, ...
                    nodes(fromIdx).x, nodes(fromIdx).y, ...
                    nodes(toIdx).x, nodes(toIdx).y, config.lineWidth);
            end
        end
    end

    % 2. 绘制已揭示的节点
    for i = revealedNodes
        drawNode(window, config, nodes(i));
    end

    % 3. 绘制未揭示的节点遮罩
    for i = 1:length(nodes)
        if ~ismember(i, revealedNodes)
            maskColor = config.colors.yellow;
            if mod(nodes(i).id, 2) == 0
                maskColor = config.colors.green;
            end
            Screen('FillRect', window, maskColor, nodeMasks(i,:));
            Screen('FrameRect', window, config.colors.black, nodeMasks(i,:), 2);
        end
    end

    % 4. 绘制未揭示的连接遮罩
    for i = 1:length(connections)
        if ~ismember(i, revealedConns)
            maskColor = config.colors.green;
            if mod(i, 2) == 0
                maskColor = config.colors.yellow;
            end
            Screen('FillRect', window, maskColor, connMasks(i,:));
            Screen('FrameRect', window, config.colors.black, connMasks(i,:), 2);
        end
    end

    % 5. 绘制倒计时
    seconds = floor(remaining / 1000);
    ms = floor(mod(remaining, 1000) / 100);
    timerText = sprintf('剩余时间: %d.%d秒', seconds, ms);
    DrawFormattedText(window, double(timerText), 50, 50, config.colors.white);
end


%% ==================== 绘制节点 ====================
function drawNode(window, config, node)
    % 根据形状类型绘制
    switch node.shapeType
        case 1 % 星形
            drawStar(window, config, node.x, node.y, config.nodeRadius, node.value);
        case 2 % 三角形
            drawTriangle(window, config, node.x, node.y, config.nodeRadius, node.value);
        case 3 % 圆形
            drawCircle(window, config, node.x, node.y, config.nodeRadius, node.value);
        case 4 % 方形
            drawSquare(window, config, node.x, node.y, config.nodeRadius, node.value);
        case 5 % 菱形
            drawDiamond(window, config, node.x, node.y, config.nodeRadius, node.value);
        case 6 % 五边形
            drawPentagon(window, config, node.x, node.y, config.nodeRadius, node.value);
    end

    % 绘制价值数字
    DrawFormattedText(window, num2str(node.value), ...
        node.x - 10, node.y - 10, config.colors.white);
end


%% ==================== 绘制星形 ====================
function drawStar(window, config, x, y, r, value)
    points = [];
    for i = 0:9
        angle = pi/2 + (2*pi*i/10);
        if mod(i, 2) == 0
            radius = r;
        else
            radius = r * 0.4;
        end
        px = x + radius * cos(angle);
        py = y - radius * sin(angle);
        points = [points; px, py];
    end
    Screen('FillPoly', window, getValueColor(config, value), points');
    Screen('FramePoly', window, config.colors.white, points', 2);
end


%% ==================== 绘制三角形 ====================
function drawTriangle(window, config, x, y, r, value)
    points = [];
    for i = 0:2
        angle = pi/2 + (2*pi*i/3);
        px = x + r * cos(angle);
        py = y - r * sin(angle);
        points = [points; px, py];
    end
    Screen('FillPoly', window, getValueColor(config, value), points');
    Screen('FramePoly', window, config.colors.white, points', 2);
end


%% ==================== 绘制圆形 ====================
function drawCircle(window, config, x, y, r, value)
    rect = [x-r, y-r, x+r, y+r];
    Screen('FillOval', window, getValueColor(config, value), rect);
    Screen('FrameOval', window, config.colors.white, rect, 2);
end


%% ==================== 绘制方形 ====================
function drawSquare(window, config, x, y, r, value)
    rect = [x-r, y-r, x+r, y+r];
    Screen('FillRect', window, getValueColor(config, value), rect);
    Screen('FrameRect', window, config.colors.white, rect, 2);
end


%% ==================== 绘制菱形 ====================
function drawDiamond(window, config, x, y, r, value)
    points = [x, y-r; x+r, y; x, y+r; x-r, y];
    Screen('FillPoly', window, getValueColor(config, value), points');
    Screen('FramePoly', window, config.colors.white, points', 2);
end


%% ==================== 绘制五边形 ====================
function drawPentagon(window, config, x, y, r, value)
    points = [];
    for i = 0:4
        angle = pi/2 + (2*pi*i/5);
        px = x + r * cos(angle);
        py = y - r * sin(angle);
        points = [points; px, py];
    end
    Screen('FillPoly', window, getValueColor(config, value), points');
    Screen('FramePoly', window, config.colors.white, points', 2);
end


%% ==================== 获取价值对应颜色 ====================
function color = getValueColor(config, value)
    colors = [
        config.colors.blue;
        [50, 150, 200];
        config.colors.green;
        [255, 200, 0];
        [255, 140, 0];
        config.colors.red;
    ];
    color = colors(value, :);
end


%% ==================== 绘制断连线段 ====================
function drawBrokenLine(window, config, x1, y1, x2, y2)
    midX = (x1 + x2) / 2;
    midY = (y1 + y2) / 2;
    gap = 20;

    dx = x2 - x1;
    dy = y2 - y1;
    len = sqrt(dx^2 + dy^2);
    dx = dx / len;
    dy = dy / len;

    % 第一段
    end1X = midX - gap * dx;
    end1Y = midY - gap * dy;
    Screen('DrawLine', window, config.colors.red, x1, y1, end1X, end1Y, config.lineWidth);

    % 第二段
    start2X = midX + gap * dx;
    start2Y = midY + gap * dy;
    Screen('DrawLine', window, config.colors.red, start2X, start2Y, x2, y2, config.lineWidth);
end


%% ==================== 选择阶段 ====================
function [response, rt] = responsePhase(window, config)
    % 绘制提示和选项
    DrawFormattedText(window, double('请选择价值最高的路径'), 'center', config.yCenter - 200, config.colors.white);

    % 绘制4个选项按钮
    buttonY = config.yCenter;
    buttonSpacing = 150;
    buttonSize = 100;
    startX = config.xCenter - (3 * buttonSpacing) / 2;

    buttonRects = zeros(4, 4);
    for i = 1:4
        x = startX + (i-1) * buttonSpacing;
        buttonRects(i, :) = [x - buttonSize/2, buttonY - buttonSize/2, ...
                             x + buttonSize/2, buttonY + buttonSize/2];
    end

    Screen('Flip', window);
    startTime = GetSecs();

    response = [];
    rt = [];

    % 等待响应（最多responseTime毫秒）
    while (GetSecs() - startTime) < (config.responseTime / 1000)
        [mx, my, buttons] = GetMouse(window);

        if buttons(1)
            for i = 1:4
                if mx >= buttonRects(i,1) && mx <= buttonRects(i,3) && ...
                   my >= buttonRects(i,2) && my <= buttonRects(i,4)
                    response = i;
                    rt = (GetSecs() - startTime) * 1000;
                    WaitSecs(0.2);
                    return;
                end
            end
        end

        % 重绘场景（鼠标悬停效果）
        DrawFormattedText(window, double('请选择价值最高的路径'), 'center', config.yCenter - 200, config.colors.white);

        for i = 1:4
            if mx >= buttonRects(i,1) && mx <= buttonRects(i,3) && ...
               my >= buttonRects(i,2) && my <= buttonRects(i,4)
                color = config.colors.yellow;
            else
                color = config.colors.white;
            end

            Screen('FrameRect', window, color, buttonRects(i,:), 5);
            DrawFormattedText(window, num2str(i), ...
                buttonRects(i,1) + buttonSize/2 - 10, ...
                buttonRects(i,2) + buttonSize/2 - 10, color);
        end

        % 显示倒计时
        remaining = config.responseTime - (GetSecs() - startTime) * 1000;
        timerText = sprintf('剩余: %.1f秒', remaining/1000);
        DrawFormattedText(window, double(timerText), 'center', config.yCenter + 150, config.colors.red);

        Screen('Flip', window);
    end

    % 超时未响应
    if isempty(response)
        response = -1;
        rt = config.responseTime;
    end
end


%% ==================== 显示反馈 ====================
function showFeedback(window, config, trialData, metadata)
    if trialData.isCorrect
        resultText = '正确！';
        resultColor = config.colors.green;
    else
        resultText = '错误！';
        resultColor = config.colors.red;
    end

    feedbackLines = {
        resultText;
        '';
        sprintf('您选择了路径 %d', trialData.response);
        sprintf('最优路径是 %d', metadata.optimalPath);
        '';
        '各路径价值：';
    };

    for i = 1:4
        if ismember(i, metadata.brokenPaths)
            status = ' (断开)';
        else
            status = '';
        end
        feedbackLines{end+1} = sprintf('  路径%d: %d分%s', i, metadata.pathValues(i), status);
    end

    % 绘制反馈
    y = config.yCenter - 200;
    for i = 1:length(feedbackLines)
        if i == 1
            color = resultColor;
        else
            color = config.colors.white;
        end
        DrawFormattedText(window, double(feedbackLines{i}), 'center', y, color);
        y = y + 50;
    end

    Screen('Flip', window);
    WaitSecs(config.feedbackTime / 1000);
end


%% ==================== 显示指导语 ====================
function showInstructions(window, config)
    instructions = {
        '欢迎参加本实验！';
        '';
        '实验说明：';
        '1. 屏幕上会出现一个路径网络';
        '2. 所有节点和连接都被方块遮盖';
        '3. 请用鼠标点击方块来揭示内容';
        '4. 探索时间为10秒';
        '5. 时间到后，您有1秒时间选择路径（1-4）';
        '6. 注意：有些路径可能是断开的！';
        '';
        '形状-分数对应：';
        '★星形=1分  △三角=2分  ●圆形=3分';
        '■方形=4分  ◆菱形=5分  ⬠五边形=6分';
        '';
        '按空格键开始实验';
    };

    y = 150;
    for i = 1:length(instructions)
        DrawFormattedText(window, double(instructions{i}), 'center', y, config.colors.white);
        y = y + 45;
    end

    Screen('Flip', window);
    waitForSpace();
end


%% ==================== 等待空格键 ====================
function waitForSpace()
    while true
        [~, ~, keyCode] = KbCheck;
        if keyCode(KbName('space'))
            WaitSecs(0.2);
            break;
        end
    end
end


%% ==================== 保存数据 ====================
function saveData(config, allTrialData)
    timestamp = datestr(now, 'yyyymmdd_HHMMSS');
    filename = fullfile(config.dataDir, sprintf('%s_%s.mat', config.subjectID, timestamp));

    data = struct();
    data.subjectID = config.subjectID;
    data.timestamp = timestamp;
    data.config = config;
    data.trials = allTrialData;

    save(filename, 'data');
    fprintf('\n数据已保存至: %s\n', filename);
end
