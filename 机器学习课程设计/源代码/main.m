%% ===================================================================
%  基于 SVM 的滚动轴承故障模式识别 —— 主程序
%  数据: CWRU 12kHz 驱动端 DE 信号
%  方法: 线性 SVM / RBF SVM(网格搜索) 对比 KNN / 朴素贝叶斯 / 逻辑回归
% ====================================================================
clear; clc; close all; rng(42);

% ---------------- 路径与参数 ----------------
baseDir = fileparts(mfilename('fullpath'));          % 源代码目录
projDir = fileparts(baseDir);                         % 课程设计目录
dataDir = fullfile(projDir, 'CWRU_data');
outDir  = fullfile(projDir, '结果图');
if ~exist(outDir, 'dir'), mkdir(outDir); end

fs      = 12000;        % 采样频率
winLen  = 1024;         % 每个样本窗口长度(点)
winStep = 1024;         % 窗口步长(不重叠)
perClass = 80;          % 每类取样本数

% ---------------- 加载并切分信号 ----------------
dataFiles = {
    fullfile(dataDir, '97_Normal.mat'), 'X097_DE_time'
    fullfile(dataDir, '105_Inner.mat'),  'X105_DE_time'
    fullfile(dataDir, '118_Ball.mat'),   'X118_DE_time'
    fullfile(dataDir, '130_Outer.mat'),  'X130_DE_time'
};
classNames = {'正常', '内圈故障', '滚动体故障', '外圈故障'};
nClass = numel(classNames);

X = []; y = [];
rawSamples = cell(1, nClass);
for c = 1:nClass
    S = load(dataFiles{c, 1});
    sig = S.(dataFiles{c, 2});
    nWin = floor(numel(sig) / winLen);
    starts = 1 : winStep : (nWin * winLen);
    starts = starts(1:perClass);
    seg = zeros(perClass, winLen);
    for i = 1:perClass
        seg(i, :) = sig(starts(i) : starts(i) + winLen - 1);
    end
    rawSamples{c} = seg(1, :);          % 保留第 1 段用于波形展示
    X = [X; seg];
    y = [y; c * ones(perClass, 1)];
end

% ---------------- 特征提取 ----------------
Xfeat = zeros(size(X, 1), 18);
for i = 1:size(X, 1)
    Xfeat(i, :) = extract_features(X(i, :), fs);
end

% ---------------- 划分训练/测试(8:2 分层) ----------------
trainIdx = []; testIdx = [];
for c = 1:nClass
    ci = find(y == c);
    ci = ci(randperm(numel(ci)));
    nTr = round(0.8 * numel(ci));
    trainIdx = [trainIdx; ci(1:nTr)];
    testIdx  = [testIdx;  ci(nTr+1:end)];
end
Xtr = Xfeat(trainIdx, :);  ytr = y(trainIdx);
Xte = Xfeat(testIdx,  :);  yte = y(testIdx);

% 标准化(仅用训练集统计量)
mu = mean(Xtr, 1); sd = std(Xtr, 1);
Xtr = (Xtr - mu) ./ sd;
Xte = (Xte - mu) ./ sd;

% ---------------- 网格搜索(分层5折交叉验证) ----------------
fprintf('===== SVM 网格搜索(5折交叉验证) =====\n');
Cset   = [0.1 1 10 100];
gset   = [0.01 0.1 1];
bestLin = struct('C', NaN, 'acc', -inf);
for C = Cset
    acc = cv_eval_svm(Xtr, ytr, C, 'linear', 1, 5);
    fprintf('  线性核 C=%-6g  CV acc=%.4f\n', C, acc);
    if acc > bestLin.acc, bestLin.acc = acc; bestLin.C = C; end
end
bestRbf = struct('C', NaN, 'g', NaN, 'acc', -inf);
for C = Cset
    for g = gset
        acc = cv_eval_svm(Xtr, ytr, C, 'rbf', g, 5);
        fprintf('  RBF核  C=%-6g gamma=%-6g  CV acc=%.4f\n', C, g, acc);
        if acc > bestRbf.acc
            bestRbf.acc = acc; bestRbf.C = C; bestRbf.g = g;
        end
    end
end

% ---------------- 训练最终模型 ----------------
modelLin = svm_mc_train(Xtr, ytr, bestLin.C, 'linear', 1);
modelRbf = svm_mc_train(Xtr, ytr, bestRbf.C, 'rbf', bestRbf.g);

% KNN: 网格搜索 k
fprintf('===== KNN 网格搜索(5折交叉验证) =====\n');
kBest = 1; kBestAcc = -inf;
for k = 1:2:15
    accs = zeros(1, 5);
    classes = unique(ytr);
    folds = cell(1, 5);
    for c = 1:numel(classes)
        ci = find(ytr == classes(c));
        ci = ci(randperm(numel(ci)));
        edges = round(linspace(1, numel(ci)+1, 6));
        for f = 1:5, folds{f} = [folds{f}; ci(edges(f):edges(f+1)-1)]; end
    end
    for f = 1:5
        te = folds{f}; tr = setdiff((1:numel(ytr))', te);
        p = knn_classify(Xtr(tr, :), ytr(tr), Xtr(te, :), k);
        accs(f) = mean(p == ytr(te));
    end
    acc = mean(accs);
    fprintf('  k=%-2d  CV acc=%.4f\n', k, acc);
    if acc > kBestAcc, kBestAcc = acc; kBest = k; end
end

modelNB  = nb_train(Xtr, ytr);
modelLR  = softmax_train(Xtr, ytr, 0.5, 800, 0.001);

% ---------------- 测试集评估 ----------------
predLin = svm_mc_predict(modelLin, Xte);
predRbf = svm_mc_predict(modelRbf, Xte);
predKnn = knn_classify(Xtr, ytr, Xte, kBest);
predNB  = nb_predict(modelNB, Xte);
predLR  = softmax_predict(modelLR, Xte);

models = {'线性SVM', 'RBF-SVM', ['KNN(k=' num2str(kBest) ')'], ...
          '朴素贝叶斯', '逻辑回归'};
preds  = {predLin, predRbf, predKnn, predNB, predLR};

fprintf('\n===== 测试集结果 =====\n');
accs = zeros(1, 5);
for m = 1:5
    [accs(m), P, R, F1, Cmat] = metrics(yte, preds{m}, 1:nClass);
    fprintf('\n[%s] 准确率 = %.2f%%\n', models{m}, accs(m)*100);
    fprintf('  精确率: %s\n', num2str(P, '%.3f '));
    fprintf('  召回率: %s\n', num2str(R, '%.3f '));
    fprintf('  F1值:   %s\n', num2str(F1, '%.3f '));
end

% ---------------- 结果保存与绘图 ----------------
results = struct();
results.classNames = classNames;
results.models = models;
results.accs = accs;
results.bestLin = bestLin;
results.bestRbf = bestRbf;
results.kBest = kBest;
results.yte = yte;
results.preds = preds;
results.Cmat = metrics(yte, predRbf, 1:nClass);
save(fullfile(outDir, 'results.mat'), 'results');

% 设置中文字体(保证标题/标签/图例中的中文不出现方框)
set(0, 'DefaultAxesFontName', 'Microsoft YaHei');
set(0, 'DefaultTextFontName', 'Microsoft YaHei');
set(0, 'DefaultLegendFontName', 'Microsoft YaHei');

% 图1: 各类信号时域波形
figure('Position', [80 80 900 640]);
for c = 1:nClass
    subplot(4, 1, c);
    t = (0:winLen-1) / fs * 1000;
    plot(t, rawSamples{c});
    xlabel('时间(ms)'); ylabel('幅值');
    title(['时域波形 — ' classNames{c}]);
    grid on;
end
exportgraphics(gcf, fullfile(outDir, '波形图.png'), 'Resolution', 150);

% 图2: 各模型测试集准确率对比柱状图
figure('Position', [80 80 720 480]);
b = bar(accs * 100);
b.FaceColor = 'flat';
colors = [0.2 0.4 0.8; 0.8 0.3 0.3; 0.3 0.7 0.4; 0.7 0.6 0.2; 0.6 0.4 0.8];
b.CData = colors;
set(gca, 'XTickLabel', models, 'FontSize', 10);
ylabel('测试集准确率(%)');
ylim([0 105]);
for m = 1:5
    text(m, accs(m)*100 + 1.5, sprintf('%.1f%%', accs(m)*100), ...
        'HorizontalAlignment', 'center', 'FontSize', 10);
end
title('五种模型测试集准确率对比');
grid on;
exportgraphics(gcf, fullfile(outDir, '准确率对比.png'), 'Resolution', 150);

% 图3: 最优模型(RBF-SVM)混淆矩阵
[~, ~, ~, ~, Cmat] = metrics(yte, predRbf, 1:nClass);
figure('Position', [80 80 720 560]);
imagesc(Cmat);
colormap(parula);
colorbar;
set(gca, 'XTick', 1:nClass, 'XTickLabel', classNames, ...
         'YTick', 1:nClass, 'YTickLabel', classNames, 'FontSize', 11);
xlabel('预测类别'); ylabel('真实类别');
for i = 1:nClass
    for j = 1:nClass
        text(j, i, num2str(Cmat(i, j)), 'HorizontalAlignment', 'center', ...
            'Color', 'w', 'FontWeight', 'bold', 'FontSize', 12);
    end
end
title('RBF-SVM 混淆矩阵');
exportgraphics(gcf, fullfile(outDir, '混淆矩阵.png'), 'Resolution', 150);

% 图4: 特征空间 PCA 降维可视化
Xall = [Xtr; Xte];
Xc = Xall - mean(Xall, 1);
[~, ~, V] = svd(Xc, 'econ');
S = Xc * V(:, 1:2);
nTr = size(Xtr, 1);
figure('Position', [80 80 720 560]);
markers = {'o', 's', '^', 'd'};
cols = [0.2 0.4 0.8; 0.8 0.3 0.3; 0.3 0.7 0.4; 0.7 0.6 0.2];
hold on;
for c = 1:nClass
    idx = find(y == c);
    sidx = zeros(size(idx));
    for i = 1:numel(idx)
        sidx(i) = find(ismember([trainIdx; testIdx], idx(i)));
    end
    plot(S(sidx, 1), S(sidx, 2), markers{c}, 'Color', cols(c, :), ...
        'MarkerFaceColor', cols(c, :), 'MarkerSize', 6);
end
legend(classNames, 'Location', 'best');
xlabel('第一主成分'); ylabel('第二主成分');
title('特征空间 PCA 降维可视化');
grid on; hold off;
exportgraphics(gcf, fullfile(outDir, 'PCA降维.png'), 'Resolution', 150);

fprintf('\n全部完成。结果图已保存到: %s\n', outDir);
