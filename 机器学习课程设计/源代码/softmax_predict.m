function pred = softmax_predict(model, X)
% softmax_predict  多分类逻辑回归预测
Z = X * model.W + model.b;
P = exp(Z - max(Z, [], 2));
P = P ./ sum(P, 2);
[~, idx] = max(P, [], 2);
pred = model.classes(idx);
end
