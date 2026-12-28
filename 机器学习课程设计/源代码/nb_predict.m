function pred = nb_predict(model, X)
% nb_predict  高斯朴素贝叶斯预测
n = size(X, 1);
C = numel(model.classes);
logp = zeros(n, C);
for c = 1:C
    mu = model.mean{c};
    va = model.var{c};
    logp(:, c) = log(model.prior(c) + eps) + ...
        sum(-0.5 * log(2 * pi * va) - ((X - mu).^2) ./ (2 * va), 2);
end
[~, idx] = max(logp, [], 2);
pred = model.classes(idx);
end
