function model = nb_train(X, y)
% nb_train  高斯朴素贝叶斯训练
classes = unique(y);
model.classes = classes;
model.prior = zeros(1, numel(classes));
model.mean = {};
model.var = {};
for c = 1:numel(classes)
    Xc = X(y == classes(c), :);
    model.prior(c) = size(Xc, 1) / size(X, 1);
    model.mean{c} = mean(Xc, 1);
    model.var{c} = var(Xc, 1) + 1e-6;   % 加小量避免除零
end
end
