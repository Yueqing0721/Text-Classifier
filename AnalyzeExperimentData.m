% AnalyzeExperimentData.m
% 分析路径价值决策实验数据
%
% 用法: AnalyzeExperimentData('data_matlab/sub01_20250115_143022.mat')
%
% 功能:
% - 计算正确率、反应时
% - 分析探索策略
% - 生成可视化图表

function AnalyzeExperimentData(dataFile)
    if nargin < 1
        error('请提供数据文件路径，例如: AnalyzeExperimentData(''data_matlab/sub01_*.mat'')');
    end

    %% 加载数据
    fprintf('正在加载数据: %s\n', dataFile);
    load(dataFile);

    if ~exist('data', 'var')
        error('数据文件格式错误');
    end

    fprintf('\n========================================\n');
    fprintf('实验数据分析报告\n');
    fprintf('========================================\n');
    fprintf('被试编号: %s\n', data.subjectID);
    fprintf('实验时间: %s\n', data.timestamp);
    fprintf('试次数量: %d\n', length(data.trials));
    fprintf('========================================\n\n');

    %% 整体表现分析
    fprintf('【整体表现分析】\n');
    fprintf('----------------------------------------\n');

    totalTrials = length(data.trials);
    correctTrials = 0;
    responses = [];
    rts = [];

    for i = 1:totalTrials
        trial = data.trials{i};
        if trial.isCorrect
            correctTrials = correctTrials + 1;
        end
        if ~isempty(trial.response) && trial.response > 0
            responses = [responses, trial.response];
        end
        if ~isempty(trial.reactionTime)
            rts = [rts, trial.reactionTime];
        end
    end

    accuracy = (correctTrials / totalTrials) * 100;

    fprintf('总试次数: %d\n', totalTrials);
    fprintf('正确试次数: %d\n', correctTrials);
    fprintf('正确率: %.2f%%\n\n', accuracy);

    % 路径选择分布
    fprintf('路径选择分布:\n');
    for i = 1:4
        count = sum(responses == i);
        percentage = (count / length(responses)) * 100;
        fprintf('  路径 %d: %d 次 (%.1f%%)\n', i, count, percentage);
    end
    fprintf('\n');

    %% 反应时分析
    fprintf('【反应时分析】\n');
    fprintf('----------------------------------------\n');

    if ~isempty(rts)
        fprintf('平均反应时: %.0f ms\n', mean(rts));
        fprintf('中位数反应时: %.0f ms\n', median(rts));
        fprintf('标准差: %.0f ms\n', std(rts));
        fprintf('最短反应时: %.0f ms\n', min(rts));
        fprintf('最长反应时: %.0f ms\n', max(rts));

        % 正确vs错误的RT
        correctRTs = [];
        incorrectRTs = [];
        for i = 1:totalTrials
            trial = data.trials{i};
            if ~isempty(trial.reactionTime)
                if trial.isCorrect
                    correctRTs = [correctRTs, trial.reactionTime];
                else
                    incorrectRTs = [incorrectRTs, trial.reactionTime];
                end
            end
        end

        if ~isempty(correctRTs)
            fprintf('\n正确试次平均RT: %.0f ms\n', mean(correctRTs));
        end
        if ~isempty(incorrectRTs)
            fprintf('错误试次平均RT: %.0f ms\n', mean(incorrectRTs));
        end
    end
    fprintf('\n');

    %% 探索策略分析
    fprintf('【探索策略分析】\n');
    fprintf('----------------------------------------\n');

    revealCounts = [];
    nodeReveals = [];
    connReveals = [];

    for i = 1:totalTrials
        trial = data.trials{i};
        if ~isempty(trial.reveals)
            revealCounts = [revealCounts, length(trial.reveals)];

            nodeCount = 0;
            connCount = 0;
            for j = 1:length(trial.reveals)
                if strcmp(trial.reveals(j).type, 'node')
                    nodeCount = nodeCount + 1;
                else
                    connCount = connCount + 1;
                end
            end
            nodeReveals = [nodeReveals, nodeCount];
            connReveals = [connReveals, connCount];
        end
    end

    fprintf('平均揭示总数: %.1f\n', mean(revealCounts));
    fprintf('平均揭示节点数: %.1f / 18\n', mean(nodeReveals));
    fprintf('平均揭示连接数: %.1f / 20\n', mean(connReveals));
    fprintf('\n');

    %% 生成图表
    fprintf('【生成可视化图表】\n');
    fprintf('----------------------------------------\n');

    % 1. 学习曲线
    figure('Name', '学习曲线', 'Position', [100, 100, 1200, 400]);

    subplot(1, 2, 1);
    isCorrectVec = zeros(1, totalTrials);
    for i = 1:totalTrials
        if data.trials{i}.isCorrect
            isCorrectVec(i) = 1;
        end
    end

    if length(isCorrectVec) >= 5
        windowSize = 5;
        movingAvg = conv(isCorrectVec, ones(1, windowSize)/windowSize, 'valid');
        plot(windowSize:totalTrials, movingAvg, 'b-', 'LineWidth', 2);
        hold on;
        yline(0.5, 'r--', 'LineWidth', 1.5);
        xlabel('试次');
        ylabel('正确率（滑动平均）');
        title(sprintf('学习曲线（窗口=%d）', windowSize));
        grid on;
        ylim([0, 1.1]);
    end

    subplot(1, 2, 2);
    if ~isempty(rts)
        scatter(1:length(rts), rts, 50, 'filled', 'MarkerFaceAlpha', 0.6);
        hold on;
        plot(1:length(rts), rts, 'b-', 'LineWidth', 0.5);

        % 趋势线
        p = polyfit(1:length(rts), rts, 1);
        trendline = polyval(p, 1:length(rts));
        plot(1:length(rts), trendline, 'r--', 'LineWidth', 2);

        xlabel('试次');
        ylabel('反应时 (ms)');
        title('反应时趋势');
        grid on;
    end

    saveas(gcf, sprintf('analysis_%s_learning.png', data.subjectID));
    fprintf('学习曲线已保存: analysis_%s_learning.png\n', data.subjectID);

    % 2. 探索热力图
    figure('Name', '节点探索热力图', 'Position', [100, 100, 800, 600]);

    % 统计每个节点被揭示的次数
    nodeRevealCounts = zeros(1, 18);
    for i = 1:totalTrials
        trial = data.trials{i};
        if ~isempty(trial.reveals)
            for j = 1:length(trial.reveals)
                if strcmp(trial.reveals(j).type, 'node')
                    nodeId = trial.reveals(j).id;
                    % nodeId是节点索引，需要映射到节点ID
                    if nodeId <= 18
                        actualNodeId = trial.nodes(nodeId).id;
                        nodeRevealCounts(actualNodeId) = nodeRevealCounts(actualNodeId) + 1;
                    end
                end
            end
        end
    end

    % 绘制热力图（简化版）
    bar(1:18, nodeRevealCounts);
    xlabel('节点ID');
    ylabel('揭示次数');
    title('节点探索频率');
    grid on;
    colormap('hot');

    saveas(gcf, sprintf('analysis_%s_heatmap.png', data.subjectID));
    fprintf('探索热力图已保存: analysis_%s_heatmap.png\n', data.subjectID);

    % 3. 反应时分布
    if ~isempty(rts)
        figure('Name', '反应时分布', 'Position', [100, 100, 1200, 400]);

        subplot(1, 2, 1);
        histogram(rts, 20, 'FaceColor', 'skyblue', 'EdgeColor', 'black');
        hold on;
        xline(mean(rts), 'r--', 'LineWidth', 2, 'Label', sprintf('Mean: %.0f ms', mean(rts)));
        xline(median(rts), 'g--', 'LineWidth', 2, 'Label', sprintf('Median: %.0f ms', median(rts)));
        xlabel('反应时 (ms)');
        ylabel('频次');
        title('反应时分布');
        grid on;

        subplot(1, 2, 2);
        if ~isempty(correctRTs) && ~isempty(incorrectRTs)
            boxplot([correctRTs, incorrectRTs], ...
                    [ones(1, length(correctRTs)), 2*ones(1, length(incorrectRTs))], ...
                    'Labels', {'正确', '错误'});
            ylabel('反应时 (ms)');
            title('正确vs错误的反应时');
            grid on;
        end

        saveas(gcf, sprintf('analysis_%s_rt.png', data.subjectID));
        fprintf('反应时分布图已保存: analysis_%s_rt.png\n', data.subjectID);
    end

    fprintf('\n========================================\n');
    fprintf('分析完成！\n');
    fprintf('========================================\n');
end
