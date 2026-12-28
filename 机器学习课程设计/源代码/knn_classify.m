function pred = knn_classify(Xtr, ytr, Xte, k)
% knn_classify  K 近邻分类(欧氏距离 + 多数投票)
n = size(Xte, 1);
pred = zeros(n, 1);
for i = 1:n
    d = sqrt(sum((Xtr - Xte(i, :)).^2, 2));
    [~, idx] = sort(d);
    nb = ytr(idx(1:k));
    pred(i) = mode(nb);
end
end
