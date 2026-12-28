function model = softmax_train(X, y, lr, epochs, lambda)
% softmax_train  多分类逻辑回归(Softmax + 梯度下降)
classes = unique(y);
C = numel(classes);
[n, d] = size(X);
Y = zeros(n, C);
for c = 1:C
    Y(y == classes(c), c) = 1;   % one-hot 编码
end
W = 0.01 * randn(d, C);
b = zeros(1, C);
for e = 1:epochs
    Z = X * W + b;
    P = exp(Z - max(Z, [], 2));
    P = P ./ sum(P, 2);
    gW = X' * (P - Y) / n + lambda * W;   % L2 正则化
    gb = mean(P - Y, 1);
    W = W - lr * gW;
    b = b - lr * gb;
end
model.W = W;
model.b = b;
model.classes = classes;
end
