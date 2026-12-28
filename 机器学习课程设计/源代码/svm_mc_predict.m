function pred = svm_mc_predict(model, X)
% svm_mc_predict  多分类 SVM 预测(投票法)
n = size(X, 1);
votes = zeros(n, numel(model.classes));
for p = 1:numel(model.models)
    dec = svm_predict(model.models{p}, X);
    a = model.pairLabels{p}(1);
    b = model.pairLabels{p}(2);
    ia = find(model.classes == a);
    ib = find(model.classes == b);
    votes(dec == 1, ia) = votes(dec == 1, ia) + 1;
    votes(dec == -1, ib) = votes(dec == -1, ib) + 1;
end
[~, predIdx] = max(votes, [], 2);
pred = model.classes(predIdx);
end
