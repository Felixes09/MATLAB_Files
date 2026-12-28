function model = svm_train(X, y, C, kernel, gamma)
% svm_train  训练二分类软间隔 SVM(对偶形式，用 quadprog 求解)
%   输入 X: n x d 特征矩阵；y: n x 1 标签(取 +1/-1)
%        C: 惩罚系数；kernel: 'linear'/'rbf'；gamma: RBF 核宽度
n = size(X, 1);
K = kernelmat(X, X, kernel, gamma);
H = K .* (y * y');
H = (H + H') / 2;              % 保证数值对称
f = -ones(n, 1);
Aeq = y';
beq = 0;
lb = zeros(n, 1);
ub = C * ones(n, 1);
opts = optimoptions('quadprog', 'Display', 'off');
alpha = quadprog(H, f, [], [], Aeq, beq, lb, ub, [], opts);

tol = 1e-5;
sv = alpha > tol;
model.alpha = alpha;
model.svX = X(sv, :);
model.svy = y(sv);
model.svalpha = alpha(sv);
model.kernel = kernel;
model.gamma = gamma;
% 偏置 b: 由支持向量求均值
Ksv_all = K(sv, :);
model.b = mean(model.svy - Ksv_all * (alpha .* y));
end
