% PathValueExperiment_Test.m
% 测试版本 - 窗口模式，时间缩短
% 用于快速测试实验流程
%
% 运行: PathValueExperiment_Test

function PathValueExperiment_Test()
    clear all;
    close all;
    sca;

    try
        %% 测试配置
        config = struct();
        config.subjectID = 'test';

        % 缩短时间参数
        config.fixationTime = 500;
        config.explorationTime = 5000;  % 5秒探索
        config.responseTime = 3000;     % 3秒选择
        config.feedbackTime = 2000;
        config.ITI = 500;

        % 空间参数
        config.nodeRadius = 35;
        config.maskSize = 80;
        config.lineWidth = 4;
        config.horizontalSpacing = 120;  % 缩小间距
        config.verticalSpacing = 80;

        % 颜色
        config.colors.black = [0, 0, 0];
        config.colors.white = [255, 255, 255];
        config.colors.gray = [128, 128, 128];
        config.colors.yellow = [255, 220, 0];
        config.colors.green = [50, 200, 50];
        config.colors.red = [200, 50, 50];
        config.colors.blue = [50, 100, 200];

        config.shapeValueMap = [1, 2, 3, 4, 5, 6];

        % 减少试次
        config.numPracticeTrials = 1;
        config.numFormalTrials = 2;

        config.dataDir = 'test_data_matlab';
        if ~exist(config.dataDir, 'dir')
            mkdir(config.dataDir);
        end

        %% Psychtoolbox初始化（窗口模式）
        fprintf('\n【测试模式】\n');
        fprintf('窗口模式，探索5秒，选择3秒\n');
        fprintf('1个练习 + 2个正式试次\n\n');

        Screen('Preference', 'SkipSyncTests', 1);

        % 窗口模式 - 指定窗口大小
        [window, windowRect] = Screen('OpenWindow', 0, config.colors.black, [100, 100, 1300, 800]);

        [config.screenXpixels, config.screenYpixels] = Screen('WindowSize', window);
        [config.xCenter, config.yCenter] = RectCenter(windowRect);

        Screen('BlendFunction', window, 'GL_SRC_ALPHA', 'GL_ONE_MINUS_SRC_ALPHA');
        HideCursor(window);
        Screen('TextFont', window, 'Arial');
        Screen('TextSize', window, 24);

        config.ifi = Screen('GetFlipInterval', window);

        %% 显示测试说明
        instructions = {
            '【测试模式】';
            '';
            '探索时间: 5秒';
            '选择时间: 3秒';
            '';
            '按空格键开始';
        };

        y = config.yCenter - 100;
        for i = 1:length(instructions)
            if i == 1
                color = config.colors.yellow;
            else
                color = config.colors.white;
            end
            DrawFormattedText(window, double(instructions{i}), 'center', y, color);
            y = y + 50;
        end
        Screen('Flip', window);
        waitForSpace();

        %% 运行测试
        % 加载主实验的核心函数
        addpath(fileparts(mfilename('fullpath')));

        % 练习
        for i = 1:config.numPracticeTrials
            fprintf('练习试次 %d\n', i);
            runTrialTest(window, config, i, true);
        end

        DrawFormattedText(window, double('练习结束\n\n按空格继续'), 'center', 'center', config.colors.white);
        Screen('Flip', window);
        waitForSpace();

        % 正式
        for i = 1:config.numFormalTrials
            fprintf('正式试次 %d\n', i);
            runTrialTest(window, config, i, false);
        end

        DrawFormattedText(window, double('测试完成！'), 'center', 'center', config.colors.white);
        Screen('Flip', window);
        WaitSecs(2);

        ShowCursor();
        sca;

        fprintf('\n测试完成！\n');

    catch ME
        ShowCursor();
        sca;
        rethrow(ME);
    end
end

function waitForSpace()
    while true
        [~, ~, keyCode] = KbCheck;
        if keyCode(KbName('space'))
            WaitSecs(0.2);
            break;
        end
    end
end

function trialData = runTrialTest(window, config, trialNumber, isPractice)
    % 简化版试次运行（复用主实验的函数）
    % 这里直接调用PathValueExperiment.m中的函数

    % 由于MATLAB函数调用限制，这里简化实现
    % 实际使用时建议直接修改PathValueExperiment.m的参数

    fprintf('  试次 %d 开始\n', trialNumber);

    % 注视点
    Screen('FillOval', window, [255,255,255], ...
        [config.xCenter-10, config.yCenter-10, config.xCenter+10, config.yCenter+10]);
    Screen('Flip', window);
    WaitSecs(config.fixationTime / 1000);

    % 简化提示
    DrawFormattedText(window, double('探索阶段...\n\n（测试模式）'), 'center', 'center', [255,255,255]);
    Screen('Flip', window);
    WaitSecs(config.explorationTime / 1000);

    % 选择
    DrawFormattedText(window, double('请选择路径 1-4'), 'center', 'center', [255,255,255]);
    Screen('Flip', window);
    WaitSecs(config.responseTime / 1000);

    if isPractice
        DrawFormattedText(window, double('反馈信息\n（测试）'), 'center', 'center', [50,200,50]);
        Screen('Flip', window);
        WaitSecs(config.feedbackTime / 1000);
    end

    WaitSecs(config.ITI / 1000);

    trialData = struct();
end
