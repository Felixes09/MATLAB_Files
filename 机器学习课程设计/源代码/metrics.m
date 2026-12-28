function [acc, P, R, F1, Cmat] = metrics(ytrue, ypred, classes)
% metrics  计算准确率、各类精确率/召回率/F1 及混淆矩阵
%   不依赖工具箱，手动构造混淆矩阵
n = numel(classes);
Cmat = zeros(n, n);
for i = 1:n
    for j = 1:n
        Cmat(i, j) = sum((ytrue == classes(i)) & (ypred == classes(j)));
    end
end
P = zeros(1, n);
R = zeros(1, n);
F1 = zeros(1, n);
for i = 1:n
    tp = Cmat(i, i);
    P(i) = tp / (sum(Cmat(:, i)) + eps);
    R(i) = tp / (sum(Cmat(i, :)) + eps);
    F1(i) = 2 * P(i) * R(i) / (P(i) + R(i) + eps);
end
acc = sum(diag(Cmat)) / sum(Cmat(:));
end
